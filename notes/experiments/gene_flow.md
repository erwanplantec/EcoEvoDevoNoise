# gene_flow

- **Config:** `configs/gene_flow.yml`
- **Data:** `data/gene_flow/`
- **Commit / jobs:** `aa484ad` · job `12993` on `real` (seeds 0-9)
- **Dates:** created 2026-12-14
- **Status:** running
- **Parent:** [baseline](baseline.md), with panmictic recombination before the mutation

## Objective

Redo, in the current code, the gene flow condition of the paper ("Conditions for radiation"; old W&B runs): does
recombination across the whole population prevent the radiation?

## Research question / hypotheses

- **Question:** with every offspring the recombinant of two random occupants, how do coverage, success rate
  (coverage > 0.5 at equilibrium), species count, H(d) and H(m) compare with the baseline?
- **H1 (old result):** gene flow lowers the success rate (old runs: 1/10 successes), and coverage at generation
  15,000 is lower than the baseline (Mann-Whitney). Refuted if coverage is equal.
- **H2:** in successful runs, fewer and larger species (coarser partition) than in the baseline.

## Protocol

- **Setup:** as [baseline](baseline.md), plus `crossover: uniform` (p = 0.5: each gene from either parent) and
  `pairing: random` (second parent drawn uniformly from the repertoire by `repertoire.select`). Every offspring is
  crossed, then mutated (σ = 0.03) as in the baseline.
- **Swept:** nothing. 1 combo x 10 seeds (0-9) = 10 runs.
- **Saved:** as the baseline. `genealogy` records the niche of the first parent only (the one whose niche the
  pairing starts from): lineages are maternal.
- **Fixed choices and why:**
  - Uniform crossover, random pairing: the simplest panmictic gene flow; local / genetic pairings (assortative
    mating) are a possible follow-up.
  - Crossover for every offspring (no asexual fraction): the code has no crossover probability.
- **Metrics:** coverage at 15,000, success rate, species counts (`src/analysis/speciation.py`), H(d), H(m), against
  [baseline](baseline.md).

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
