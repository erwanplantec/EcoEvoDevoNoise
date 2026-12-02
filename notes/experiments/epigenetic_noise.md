# epigenetic_noise

- **Config:** `configs/epigenetic_noise.yml`
- **Data:** `data/epigenetic_noise/sigma=<S>/`
- **Commit / jobs:** `413f12a` · job `10132` on `real` (seeds 0-9)
- **Dates:** created 2026-12-02
- **Status:** running
- **Parent:** [baseline](baseline.md): only the amplitude of the developmental noise changes

## Objective

Measure how the amplitude of the noise in development (z ~ N(0, σ²), input of the hypernetwork) affects the
evolutionary dynamics, down to the limit of a deterministic development.

## Research question / hypotheses

- **Question:** does σ change the expansion after the opening (speed, final coverage), the developmental and
  mutational distributions (H(d), H(m), Djs), and the lineages?
- _Hypotheses: to be written before launch._

## Protocol

- **Setup:** identical to the baseline except `policy.sigma`.
- **Swept:** `policy.sigma` → 0, 0.001, 0.01, 0.05, 0.1, 0.5. 6 combos × 10 seeds (`--seeds 0-9`) = 60 runs.
- **Saved:** as in the baseline (~470 MB per run, ~28 GB in total).
- **Fixed choices and why:**
  - 0 is the control: one genotype = one behaviour (no other stochasticity in the task), so H(d) = 0. The
    network has biases, so z = 0 still gives non-trivial, evolvable weights.
  - 0.05 repeats the baseline, so that all the conditions come from the same config.
  - Roughly logarithmic values, from the pilot below: H(d) saturates around 0.1-0.2, and evolved genotypes are
    already variable at 0.01, hence 0.001 to look for a lower limit.
  - σ is fixed, not evolved, but its effect is: evolution can amplify or dampen z through the network weights.
    σ sets the scale of the noise, not the developmental variability reached.
  - Same seed = same random keys across conditions: runs with the same seed start from the same initial genotypes.
- **Metrics:** those of the baseline. The evaluation uses the σ of the run. H(m) also includes the developmental
  noise (each mutant is developed once), so it is not a purely mutational effect when σ > 0; only at σ = 0 is it.

### Pilot: H(d) as a function of σ

Genotypes re-evaluated with another σ, without evolving them under it. Mean `H_128` (64 developments each) over 48
random genotypes, and 48 genotypes of the baseline (first 16 of the sample of seeds 0-2) at three generations.

| σ | random | gen 500 | gen 5,000 | gen 15,000 |
|---|---|---|---|---|
| 0 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.01 | 0.00 | 1.04 | 0.88 | 0.80 |
| 0.025 | 0.02 | 1.48 | 1.34 | 1.11 |
| 0.05 (baseline) | 0.06 | 1.73 | 1.76 | 1.49 |
| 0.1 | 0.09 | 1.80 | 2.11 | 1.90 |
| 0.2 | 0.16 | 1.71 | 2.22 | 2.04 |
| 0.4 | 0.25 | 1.64 | 2.09 | 1.96 |
| 0.8 | 0.34 | 1.61 | 1.91 | 1.80 |
| 1.6 | 0.40 | 1.56 | 1.88 | 1.77 |

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
