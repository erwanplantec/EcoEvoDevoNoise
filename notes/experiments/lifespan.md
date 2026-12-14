# lifespan

- **Config:** `configs/lifespan.yml`
- **Data:** `data/lifespan/max_age=<A>/`
- **Commit / jobs:** `aa484ad` · job `12999` on `real` (seeds 0-9)
- **Dates:** created 2026-12-14
- **Status:** running
- **Parent:** [baseline](baseline.md), sweeping `repertoire.max_age`

## Objective

Redo, in the current code, the lifespan values of the paper (tau = 16, 32 gave 88% and 91% coverage in the old
runs, against ~70% for tau = 4): how much of the incomplete coverage is due to the renewal of niches?

## Research question / hypotheses

- **Question:** how do equilibrium coverage, success rate, species count, H(d) and H(m) change with the lifespan?
- **H1:** coverage at generation 15,000 increases with `max_age` (old: 0.72 / 0.88 / 0.91 for tau 4 / 16 / 32).
  Refuted if it is flat.
- **H2 (open):** a longer lifespan weakens the renewal pressure on variation: lower H(d) / H(m) after the expansion?

## Protocol

- **Setup:** as [baseline](baseline.md), except `repertoire.max_age`.
- **Swept:** `repertoire.max_age` -> 5, 9, 17, 33, i.e. old `max_age` (paper tau) 4, 8, 16, 32 (old n = new n + 1,
  see the ageing fix in [baseline](baseline.md)). 4 combos x 10 seeds (0-9) = 40 runs. 5 repeats the baseline, so
  that all the conditions come from one config.
- **Saved:** as the baseline.
- **Metrics:** coverage at 15,000, success rate, species counts, H(d), H(m), against max_age.

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
