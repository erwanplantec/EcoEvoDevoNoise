# warmup

- **Config:** `configs/warmup.yml`
- **Data:** `data/warmup/warmup=<W>/`
- **Commit / jobs:** `f6a1d50` · job `10037` on `real` (seeds 0-9)
- **Dates:** created 2026-12-02
- **Status:** running
- **Parent:** [baseline](baseline.md): only the warmup length changes

## Objective

Measure how the time spent confined to a small viable zone, before the rest of the space opens, affects what
evolution does afterwards.

## Research question / hypotheses

- **Question:** does a longer warmup change the expansion after the opening (speed, final coverage), the
  developmental and mutational distributions (H(d), H(m), Djs), and the lineages?
- _Hypotheses: to be written before launch._

## Protocol

- **Setup:** identical to the baseline except `intervention.warmup`.
- **Swept:** `intervention.warmup` → 500, 1000, 2000, 4000. 4 combos × 10 seeds (`--seeds 0-9`) = 40 runs.
- **Saved:** as in the baseline (population every 10 generations, parentage at every generation, 32 full
  individuals every 100, metrics and evaluation every 10, last checkpoint).
- **Fixed choices and why:**
  - 15,000 generations for all: the longest warmup leaves 11,000 generations after the opening.
  - 500 repeats the baseline, so that all the conditions come from the same config.
  - Same seed = same random keys across conditions: runs with the same seed start from the same initial population.
- **Metrics:** those of the baseline, compared both at equal generation and at equal time since the opening
  (generation - warmup), because a longer warmup leaves less time to expand.

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
