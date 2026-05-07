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
uv run python -m scripts.analyse <group_id>
```

## Architecture

### Execution Flow

`scripts/run_experiment.py` loads a YAML config and wires up four components:

1. **Algorithm** (`src/qd/`) — repertoire class + mutation function + CVT centroids
2. **Policy** (`src/policy/`) — neural network whose *array parameters* are evolved
3. **Task** (`src/tasks/`) — evaluates a policy, returns fitness + behavior descriptor
4. **Intervention** (`src/intervention/`, optional) — modifies the repertoire mid-run (e.g., extinction events)

The training loop is built by `src/qd/train.make_train_fn` and JIT-compiled via JAX. Results are saved to `data/<run_id>/` and zipped after completion.

### Registry Pattern

All swappable components use string-keyed registries in their `__init__.py`. The config `which` field selects the implementation:

| Registry | Keys |
|---|---|
| `REPERTOIRES` | `me`, `spe_me`, `greedy_me`, `deep_me`, `renew_me`, `stochastic_me`, `stochastic_spe`, `implicit_me`, `spe_mome`, `ga`, `me_prox` |
| `MUTATIONS` | `continuous`, `evolvable`, `annealed` |
| `CROSSOVERS` | `uniform`, `arithmetic`, `single_point` |
| `PAIRINGS` | `random`, `local`, `nearest`, `radius`, `genetic` |
| `POLICIES` | `rand`, `direct`, `hypernet`, `plastic_hypernet`, `simple_hypernet`, `neuron_hypernetwork`, `hypernca`, `neuron_nca`, `grn` |
| `TASKS` | `kpx` (Kheperax robot), `topo` (topology), `simple`, `grn`, `grn_dyn` |
| `INTERVENTIONS` | `extinction`, `viability`, `continuous_viability`, `fixed_viability`, `islands` |

### Policy Encoding

Policies are Equinox modules. Only the *array leaves* (parameters) are evolved; the static structure (architecture) is shared. The training system separates them with `eqx.partition`/`eqx.combine`:
- `policy_fctry` — factory that instantiates a fresh policy given a JAX key
- `prms_to_policy` — reconstructs a full policy from evolved parameter arrays

### Config Format (`configs/*.yml`)

```yaml
N: 512                  # population size
K: 4                    # tournament size / offspring per step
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

crossover:              # optional
  which: "uniform"
  # ...

pairing:                # optional, controls crossover partner selection
  which: "random"
  # ...

intervention:           # optional
  which: "extinction"
  # ...

iterates_on: "mutation.sigma_zero"  # optional: sweep over this config key
```

When `iterates_on` is set, the runner sweeps over the list/range at that config path, launching a separate `run()` for each value. `range(start,stop,steps)` and `random(min,max,samples)` string expressions are supported.

### Checkpointing

`src/ckpt.py` handles serialization of repertoire states. Per-run data lands in `data/<group_id>/<seed>/`:
- `ckpts/` — full repertoire checkpoints (overwritten each step unless `-kac`)
- `samples/` — small sampled repertoires (size controlled by `-ss`, all kept)

After all seeds complete, the config is saved to `data/<group_id>/cfg.pkl`, the entire folder is zipped to `data/<group_id>.zip`, and the unzipped version is deleted.

When W&B logging is enabled, `group_id` is a W&B-generated run ID for grouping seeds; otherwise it is a timestamp.

### Analysis

`src/analysis/` contains post-hoc analysis utilities:
- `tree_analysis.py` — lineage/sprout analysis for detecting transient cluster lineages using DBSCAN; entry point is `sprout_analysis(pcs_per_step, ...)`
- `species.py` — species-level trajectory analysis
- `genetic.py` — genetic diversity metrics
- `counterfactual.py` — counterfactual analysis tools
