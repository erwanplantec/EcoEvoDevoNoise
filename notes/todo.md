# TODO

## Paper figures

### Fig. 1 (`fig:method`, `figures_v2/methods.pdf`)

- [x] Notation: label the ecological space $\mathcal{E}$ (the math notation was lost in the figure export).
- [ ] Start position: replace the × in the bottom row of panel B with the white circle used everywhere else.

### Fig. 4 (`fig:variations`, `figures_v2/var_and_niches.pdf`; scripts `events_coverage.py`, `event_curves.py`, `fig4.py`)

- [ ] Check the methods behind the caption against the scripts:
  - final niche window: generations 1000–2000 (intended) vs 951–1000 in `event_curves.py` (K = 50 up to G = 1000);
  - event selection (JS divergence to the ancestral niche > 0.3): not in the scripts, `EVENTS` is hard-coded;
  - realized row: grey is the rest of the population in `fig4.py` (described as the ancestral niche);
  - reference generation of the example grid: 1000 (`--reference 1000 1`) vs 1100 (last column).

### Fig. 5 (`fig:samples`, `figures_v2/niche_setting.pdf`; scripts `species_interactions.py`, `species_variation.py`)

- [ ] Add an illustration showing that each species' variational domain coincides with its realised niche (e.g. realised
  and mutational partitions side by side for one seed): panel C shows the mutational partition only.
- [ ] Add a plot of the divergence over time between individual mutational distributions and the realised niche of
  their species (species level).

### Evolution of Variation: orthogonal developmental and mutational distributions (to discuss, 2026-12-17)

- [ ] Add to the results the cases where the developmental and mutational distributions of an individual are
  orthogonal (main axes of variation at a large angle in ecological space), with a figure in the appendix.
  Starting point: `scripts/figures/dev_mut_alignment.py` (angle between the first principal axes of D and M,
  histogram + examples of the least aligned individuals, `--min-elongation` to keep only elongated distributions).
  To decide: how frequent and when (generation, species), what to claim, which runs (baseline / baseline_long).
