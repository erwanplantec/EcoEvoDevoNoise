# annealing

- **Config:** `configs/annealing.yml`
- **Data:** `data/annealing/decay=<D>_sigma=<S>/`
- **Commit / jobs:** `2d06254` · job `10248` on `real` (σ = 0.05, seeds 0-9); `4d6be67` · job `12103` (σ = 0, seeds 0-9)
- **Dates:** created 2026-12-02
- **Status:** running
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
- **Swept:** `mutation.decay` → 0, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4; `policy.sigma` (developmental noise) → 0.05, 0.
  12 combos × 10 seeds (`--seeds 0-9`) = 120 runs.
- **Added afterwards (2026-12-09):** σ = 0 (no developmental noise). The first 60 runs (σ = 0.05, job `10248`)
  were moved from `decay=<D>/` to `decay=<D>_sigma=0.05/` by `scripts/migrate_sweep.py`; the σ = 0 runs are the odd
  combos (`--combos 1,3,5,7,9,11`).
- **Saved:** 32 full individuals every 500 generations, evaluation every 50, last checkpoint (every 5,000). As in
  the baseline: metrics and population every 10, parentage at every generation. Roughly 1.5 GB per run (estimate).
- **Launch:** `--time=12:00:00`. The baseline (15k generations) took 20 min to 1 h depending on the node, i.e.
  up to ~6.7 h for 100k.
- **Fixed choices and why:**
  - g is the depth of the lineage (`genotype_infos.generation`), not the training step. In the baseline (seeds 0-4,
    up to 15k steps) g ≈ 0.377 × step. The table below assumes that this holds under annealing and up to 100k;
    check with `avg_generation`.
  - Decay 0 is the control (constant σ = 0.03): the baseline stops at 15k generations.
  - 1e-6 anneals over most of the run; 5e-5 and 1e-4 reach the floor soon after the zone opens (step 500).
  - Mutation `warmup` 0: the decay starts at generation 0, not when the zone opens (g ≈ 185). At step 500, σ is
    already 0.021 for 5e-5 and 0.011 for 1e-4 (at least 0.028 for the others).
- **Metrics:** those of the baseline. H(m) is measured with the current (annealed) σ of each genotype, so it
  decreases with σ even if the genotypes are equally robust.

### Expected σ

| decay | step 500 | step 1k | step 5k | step 10k | step 50k | step 100k | floor reached at step |
|---|---|---|---|---|---|---|---|
| 0 | 0.0300 | 0.0300 | 0.0300 | 0.0300 | 0.0300 | 0.0300 | never |
| 1e-6 | 0.0298 | 0.0296 | 0.0281 | 0.0262 | 0.0112 | 0.0001 | ~79k |
| 5e-6 | 0.0291 | 0.0281 | 0.0206 | 0.0111 | 0.0001 | 0.0001 | ~16k |
| 1e-5 | 0.0281 | 0.0262 | 0.0111 | 0.0001 | 0.0001 | 0.0001 | ~7.9k |
| 5e-5 | 0.0206 | 0.0111 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | ~1.6k |
| 1e-4 | 0.0111 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | ~800 |

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
