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
- `-p / --project` — W&B project name
- `-r / --reps` — number of random seeds to run
- `-s / --seed` — base random seed
- `-fcf / --full_ckpt_frequency` — checkpoint every N steps (default: 1000)
- `-sf / --sample_frequency` — save sampled repertoire every N steps (-1 = off)
- `-ef / --eval_frequency` — evaluation frequency (default: 1)

**Quick dev run (uses `configs/dev.yml`):**
```bash
uv run python -m scripts.run_experiment dev --log=0 -r=1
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
| `POLICIES` | `rand`, `direct`, `hypernet`, `plastic_hypernet`, `simple_hypernet`, `neuron_hypernetwork`, `hypernca`, `neuron_nca`, `grn` |
| `TASKS` | `kpx` (Kheperax robot), `topo` (topology), `simple`, `grn` |
| `INTERVENTIONS` | `extinction`, `viability`, `continuous_viability`, `fixed_viability`, `islands` |

### Policy Encoding

Policies are Equinox modules. Only the *array leaves* (parameters) are evolved; the static structure (architecture) is shared. The training system separates them with `eqx.partition`/`eqx.combine`:
- `policy_fctry` — factory that instantiates a fresh policy given a JAX key
- `prms_to_policy` — reconstructs a full policy from evolved parameter arrays

### Config Format (`configs/*.yml`)

```yaml
N: 512          # population size
K: 4            # tournament size / offspring per step
train_steps: 5000
nb_centroids: 1024

policy:
  which: "rand"   # selects from POLICIES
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

intervention:        # optional
  which: "extinction"
  # ...

iterates_on: "mutation.sigma_zero"  # optional: sweep over this config key
```

When `iterates_on` is set, the runner sweeps over the list/range at that config path, launching a separate `run()` for each value. `range(start,stop,steps)` and `random(min,max,samples)` string expressions are supported.

### Checkpointing

`src/ckpt.py` handles serialization of repertoire states. Per-run data lands in `data/<group_id>/<seed>/`:
- `ckpts/` — full repertoire checkpoints at a given frequency
- `samples/` — small sampled repertoires (size controlled by `--sample_size`)

The folder is zipped and the unzipped version deleted after each run group.
