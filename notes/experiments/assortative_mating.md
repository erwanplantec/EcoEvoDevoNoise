# assortative_mating

- **Config:** `configs/assortative_mating.yml`
- **Data:** `data/assortative_mating/temperature=<T>/`
- **Commit / jobs:** `3c039a8` · job `13010` on `real` (seeds 0-9)
- **Dates:** created 2026-12-14
- **Status:** running
- **Parent:** [gene_flow](gene_flow.md) (uniform crossover before the mutation), with the second parent drawn near the
  first one in ecological space instead of at random

## Objective

Assortative mating in ecological space: does restricting gene flow to ecologically close partners restore the
radiation that panmictic gene flow ([gene_flow](gene_flow.md)) prevents?

## Research question / hypotheses

- **Question:** as the mating radius shrinks, how do coverage, success rate, species count and partition granularity,
  H(d) and H(m) move from the panmictic condition ([gene_flow](gene_flow.md)) to the asexual one ([baseline](baseline.md))?
- **H1:** success rate and coverage at 15,000 increase as the temperature decreases; refuted if flat.
- **H2:** species count increases as the temperature decreases (gene flow homogenises within the mating radius).
- **H3 (open):** at small radius, hybrids of neighbouring species fall between their territories: do species
  boundaries sharpen, or do neighbouring species merge?

## Protocol

- **Setup:** as [gene_flow](gene_flow.md), except `pairing: local` (`src/qd/pairing.py`): the partner of a parent in
  niche i is drawn among the occupied niches j != i with weight exp(-|c_i - c_j|^2 / T), c the centroids.
- **Swept:** `pairing.temperature` -> 0.1, 0.01, 0.001 (mating radius ~ sqrt(T): 0.32, 0.1, 0.03). 3 combos x 10
  seeds (0-9) = 30 runs.
- **Saved:** as the baseline; genealogy records the first parent only (maternal lineages).
- **Fixed choices and why:**
  - Panmictic reference = [gene_flow](gene_flow.md) (random pairing, already running), not repeated here. `local` with
    T = inf would be the same up to the exclusion of the own niche.
  - Neighbouring niches are ~0.08 apart (median nearest-centroid distance, baseline seed 0), so T = 0.001 is almost
    nearest-niche mating, T = 0.01 a few neighbours, T = 0.1 a region the size of a large species territory.
- **Metrics:** coverage at 15,000, success rate, species counts, H(d), H(m), against T, with [gene_flow](gene_flow.md)
  (T = inf) and [baseline](baseline.md) (no crossover) at both ends.

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
