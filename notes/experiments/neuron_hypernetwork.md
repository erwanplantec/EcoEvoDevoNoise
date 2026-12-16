# neuron_hypernetwork

- **Config:** `configs/neuron_hypernetwork.yml`
- **Data:** `data/neuron_hypernetwork/sigma=<S>/`
- **Commit / jobs:** `1b9d4ed` · job `13318` on `real` (seeds 0-9)
- **Dates:** created 2026-12-16
- **Status:** running
- **Parent:** [baseline](baseline.md), with the hypernetwork replaced by the neuron hypernetwork (`neuron_hypernetwork`)

## Objective

Check that the decoupling of the developmental and mutational distributions seen with the hypernetwork (H(d) goes
down, H(m) stays high) is not a property of one genotype-phenotype map: replicate the baseline with a second
indirect encoding, alongside [direct](direct.md).

## Research question / hypotheses

- **Question:** with an encoding that grows the network neuron by neuron, do H(d), H(m) and JS(d, m) follow the
  same course as in the baseline, and does the developmental noise play the same role?
- **H1 (replication):** at sigma = 0.05, H(d) decreases after the opening while H(m) stays high, as in the
  baseline. Refuted if H(d) and H(m) move together (both down, or both up).
- **H2:** at sigma = 0 (deterministic development), H(d) = 0 and H(m) is purely mutational; coverage and H(m)
  are compared with sigma = 0.05 to see what the developmental noise adds, as in [epigenetic_noise](epigenetic_noise.md).
- **H3:** at sigma = 0.1, the higher noise is dampened by evolution (H(d) lower than for random genotypes at the
  same sigma at the end of the run).

## Protocol

- **Setup:** as the baseline, except `policy`. The neuron hypernetwork: z ~ N(0, sigma^2) (2 latents) -> linear
  layer -> 5 layers of 1D transposed convolutions (kernel 2, stride 2; channels 128, 64, 32, 16, 11, 11), starting
  from one cell and doubling at each layer, to 32 neurons. Channel 0 of every layer is a growth mask (a neuron
  lives if it and all its ancestors have channel 0 > 0), channels 1 and 2 of the last layer give the bias and
  log time constant, channels 3-10 an 8-dimensional code s_i per neuron; W = s O s^T / sqrt(8) with O an evolved
  8 x 8 matrix. 22,552 evolved parameters (11,213 for the hypernetwork).
- **Swept:** `policy.sigma` -> 0, 0.05, 0.1. 3 combos x 10 seeds (0-9) = 30 runs.
- **Saved:** as the baseline (samples every 100 x 32, population every 10, genealogy, evaluation every 10, 32 x 64).
- **Fixed choices and why:**
  - `mask_bias: 1.0` (new constructor argument, default 0 = previous behaviour): adds 1 to the initial bias of
    the mask channel of every layer. Without it, a neuron survives only if its cell has a positive mask channel at all 5
    layers: about 2 % of the neurons live in random genotypes, the output neurons are dead in ~98 % of them and
    the robots barely move (512 random genotypes reach 11 cells of a 16 x 16 grid, against 52 for the
    hypernetwork). With it, all the neurons are alive at the start and random genotypes reach 49 cells. Only the
    initial genotypes change: the bias is evolved, so pruning stays possible.
  - `size` is the number of neurons (power of 2; it was half of it before 2026-12-16, no run used it).
  - `init_sz: 128` (constructor default 256 = 88k parameters): same order of size as the hypernetwork (2x;
    `init_sz: 64` gives 6k, 0.55x). sigma_mut stays 0.03 per parameter as in the baseline, applied to twice as
    many parameters.
  - sigma = 0.05 as the baseline. For random genotypes the developmental spread of the weights relative to their
    size is larger than with the hypernetwork (std over developments / mean |W|: 0.0036 vs 0.0004), so the
    noise is not too weak to be seen. 0.1 for a stronger noise (the highest value of [direct](direct.md)); 0 as the deterministic control.
  - The counterfactual script finds the noise as `policy.sigma` (`noise_field`), as for the hypernetwork.
  - `scripts/figures/variation_channelling.py` reads W (32 x 32): applies as is, but masked neurons have zero
    variance.
- **Metrics:** coverage, H(d), H(m), JS(d, m) over time, compared with the baseline (= hypernetwork, sigma 0.05)
  and [direct](direct.md); number of living neurons (`mask`) over time; counterfactual matrices
  (`scripts/counterfactual.py`).

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
