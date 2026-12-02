# baseline_short

- **Config:** `configs/baseline_short.yml`
- **Data:** `data/baseline_short/`
- **Commit / jobs:** `e5787c0` · job `10030` on `real` (seeds 0-9, `--exclude=grime`)
- **Dates:** created 2026-12-02
- **Status:** running
- **Parent:** [baseline](baseline.md): 5,000 generations instead of 15,000, samples and population saved at every generation

## Objective

Same evolution as the baseline, observed at the finest time resolution: warmup (500 generations), opening
of the viable zone and the expansion that follows.

## Research question / hypotheses

- **Question:** descriptive. What do the lineages and the developmental / mutational distributions look like
  from one generation to the next, which the baseline (population every 10, samples every 100) cannot show?
- _Hypotheses: to be written before launch, if any._

## Protocol

- **Setup:** identical to the baseline for everything that affects evolution.
- **Swept:** nothing. 1 combo × number of seeds given with `--seeds`.
- **Saved:** 32 full individuals and the whole population (projected to 128 dims) at every generation; parentage
  at every generation; metrics and evaluation (32 genotypes × 64) every 10; last full checkpoint (every 500).
- **Fixed choices and why:**
  - Individuals live 5 generations, so each one is in the population record several times.
  - Same seed = same random keys as the baseline: seed k replays the first 5,000 generations of baseline seed k,
    up to rounding differences (GPU model, centroids). Not independent replicates of it.
- **Metrics:** as in the baseline, plus lineages at every generation.

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
