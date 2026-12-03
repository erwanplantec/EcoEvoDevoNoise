# ga

- **Config:** `configs/ga.yml`
- **Data:** `data/ga/`
- **Commit / jobs:** `87fd448` · job `10348` on `real` (seeds 0-9)
- **Dates:** created 2026-12-03
- **Status:** running
- **Parent:** [baseline](baseline.md): `ga` repertoire instead of `me`

## Objective

Separate what comes from the niches of MAP-Elites from what comes from selection, mutation and developmental noise,
by removing the niches.

## Research question / hypotheses

- **Question:** without niches, how do coverage, H(d), H(m) and the evolutionary tree differ from the baseline?
- _Hypotheses: to be written before launch._

## Protocol

- **Setup:** identical to the baseline except the repertoire. `ga`: at each generation the 512 fittest among the 4096
  offspring and the living population survive, whatever their descriptors; parents are drawn uniformly.
- **Swept:** nothing. 1 combo × 10 seeds (`--seeds 0-9`) = 10 runs.
- **Saved:** as in the baseline, except the genealogy (needs fixed niches): lineages only from the projected population.
- **Fixed choices and why:**
  - Population size 512 = number of niches of the baseline, whose living population is smaller (77% coverage at
    generation 15,000 for seed 0).
  - `max_age` 5 has the same meaning as in the baseline (`ga` let individuals live one generation more; fixed
    2026-12-03).
  - Same warmup: an individual dies if the niche of its descriptor is outside the zone. It is applied after the
    truncation, so the population can be smaller than 512 during the warmup.
  - Energy fitness (as in the baseline) is maximal for a robot that does not move: without niches, selection favours
    staying at the start position.
- **Metrics:** those of the baseline. `coverage` and `qd_score` are computed on the niches of the descriptors of the
  population (best individual per niche); `avg_fitness` and the distances on the individuals; `population_size` is new.

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
