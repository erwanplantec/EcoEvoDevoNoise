# annealing

- **Config:** `configs/annealing.yml`
- **Data:** `data/annealing/decay=<D>/`
- **Commit / jobs:** _on launch_
- **Dates:** created 2026-12-02
- **Status:** planned
- **Parent:** [baseline](baseline.md): annealed mutation size instead of a constant one, 100k generations instead of 15k

## Objective

Measure how progressively reducing the mutation size, at different rates, affects the evolutionary dynamics.

## Research question / hypotheses

- **Question:** does the decay rate change coverage, the developmental and mutational distributions (H(d), H(m),
  Djs), and the lineages, compared with a constant mutation size?
- _Hypotheses: to be written before launch._

## Protocol

- **Setup:** identical to the baseline except the mutation: `annealed`, linear,
  σ = clip(0.03 - decay × g, 1e-4, 0.03), and 100,000 generations.
- **Swept:** `mutation.decay` → 0, 4e-7, 8e-7, 1.6e-6, 4e-6, 8e-6. 6 combos × 10 seeds (`--seeds 0-9`) = 60 runs.
- **Saved:** 32 full individuals every 500 generations, evaluation every 50, last checkpoint (every 5,000). As in
  the baseline: metrics and population every 10, parentage at every generation. Roughly 1.5 GB per run (estimate).
- **Launch:** `--time=12:00:00`. The baseline (15k generations) took 20 min to 1 h depending on the node, i.e.
  up to ~6.7 h for 100k.
- **Fixed choices and why:**
  - g is the depth of the lineage (`genotype_infos.generation`), not the training step. In the baseline (seeds 0-4,
    up to 15k steps) g ≈ 0.377 × step. The table below assumes that this holds under annealing and up to 100k;
    check with `avg_generation`.
  - Decay 0 is the control (constant σ = 0.03): the baseline stops at 15k generations.
  - 8e-7 reaches the floor at the end of the run, 4e-7 halves σ, the others reach it earlier.
  - Mutation `warmup` 0: the decay starts at generation 0, not when the zone opens (g ≈ 185). At step 500, σ is
    still at least 0.028 in all the conditions.
- **Metrics:** those of the baseline. H(m) is measured with the current (annealed) σ of each genotype, so it
  decreases with σ even if the genotypes are equally robust.

### Expected σ

| decay | step 10k | step 15k | step 50k | step 100k | floor reached at step |
|---|---|---|---|---|---|
| 0 | 0.0300 | 0.0300 | 0.0300 | 0.0300 | never |
| 4e-7 | 0.0285 | 0.0277 | 0.0225 | 0.0149 | after the end |
| 8e-7 | 0.0270 | 0.0255 | 0.0149 | 0.0001 | ~99k |
| 1.6e-6 | 0.0240 | 0.0210 | 0.0001 | 0.0001 | ~50k |
| 4e-6 | 0.0149 | 0.0074 | 0.0001 | 0.0001 | ~20k |
| 8e-6 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | ~10k |

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
