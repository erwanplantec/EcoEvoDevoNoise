# direct

- **Config:** `configs/direct.yml`
- **Data:** `data/direct/`
- **Commit / jobs:** `b4e4551` · job `11884` (seeds 0-9, 40 runs)
- **Dates:** created 2026-12-08
- **Status:** running
- **Parent:** [baseline](baseline.md), with the hypernetwork replaced by a direct encoding of the CTRNN

## Objective

See whether the dynamics of the baseline (coverage, H(d), H(m), lineages) come from the indirect encoding: with a
direct encoding, mutations and developmental noise act on each weight independently instead of going through the
low-dimensional latent space of the hypernetwork.

## Research question / hypotheses

- **Question:** without the genotype-phenotype map of the hypernetwork, how do coverage, H(d), H(m) and the tree
  differ from the baseline, and how do they depend on the developmental noise?
- **H1:** the hypernetwork channels variation: with the direct encoding, the mutational distribution is less
  structured (H(m) and JS(d, m) differ from the baseline at equal sigma_mut).
- **H2:** H(d) grows with sigma_epigenetic; at 0 (deterministic development) H(d) = 0 and only mutation produces
  variation. Whether evolution then reduces H(d) as in the baseline (canalization) is the main thing to look at.

## Protocol

- **Setup:** as the baseline, except `policy`: `direct`, 32 neurons (W 32 x 32, time constants and biases evolved:
  1088 parameters instead of 11213 for the hypernetwork). Development adds N(0, sigma_epigenetic^2) to every weight.
- **Swept:** `policy.sigma_epigenetic` -> 0, 0.01, 0.05 (= latent sigma of the hypernetwork), 0.1.
  4 combos x 10 seeds (0-9) = 40 runs.
- **Saved:** as the baseline (samples every 100 x 32, population every 10, genealogy, evaluation every 10, 32 x 64).
- **Fixed choices and why:**
  - sigma_epigenetic is not comparable with the latent sigma of the hypernetwork (noise on 2 latents through a
    deconvolution vs on 1024 weights): swept instead of matched, 0.05 included for reference.
  - sigma_mut stays 0.03 per parameter, as in the baseline, but on far fewer parameters, and weights are not bounded
    (the hypernetwork ends with a tanh).
  - Initial genotypes have W = 0 (constructor of the direct policy; only time constants and biases are random): the
    initial population is less diverse than with the hypernetwork.
- **Metrics:** coverage, H(d), H(m), JS(d, m), genetic diversity, lineages; counterfactual matrices
  (scripts/counterfactual.py: `sigma_epigenetic` is the developmental noise there).

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
