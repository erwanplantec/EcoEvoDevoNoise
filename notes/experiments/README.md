# Experiment notes

One experiment = one config = one note, at mirrored paths:

| | |
|---|---|
| config | `configs/<xx>/<cfg>.yml` |
| note | `notes/experiments/<xx>/<cfg>.md` (start from `TEMPLATE.md`) |
| data | `data/<xx>/<cfg>/[<combo>/]seed_<N>/` |

1. **Before running:** write the objective, research question / hypotheses, and protocol (setup
   relative to the parent experiment, what is swept, why each choice). Status `planned`.
2. **On launch:** add the commit, job id (if any) and seeds. Status `running`.
3. **When the results are in:** fill Results (metrics per condition across seeds) and Discussion
   (answer the question, check the hypotheses, caveats), then Next steps. Status `done`.

Ideas not yet designed get a short note with status `todo` (objective, question, open choices).

## Index

| Experiment | Status | Question | Outcome |
|---|---|---|---|
| [baseline](baseline.md) | running | Reference run (settings of the old group `9lkotdaj` + ageing fix): coverage, H(d), H(m) over time | |
| [baseline_short](baseline_short.md) | running | Baseline over 5k generations, samples and population saved at every generation | |
| [warmup](warmup.md) | running | Does the length of the confinement before the opening change coverage, H(d), H(m) and lineages? | |
| [maps](maps.md) | running | Do coverage, H(d), H(m) and lineages depend on the maze? | |
| [ga](ga.md) | running | Without niches (genetic algorithm), how do coverage, H(d), H(m) and the tree differ from the baseline? | |
| [epigenetic_noise](epigenetic_noise.md) | running | Does the amplitude of developmental noise change coverage, H(d), H(m) and lineages? | |
| [annealing](annealing.md) | running | Does the decay rate of the mutation size change coverage, H(d), H(m) and lineages over 100k generations? | |
| [direct](direct.md) | running | With a direct encoding instead of the hypernetwork, how do coverage, H(d), H(m) and lineages change, as a function of the developmental noise? | |
| [direct_warmup](direct_warmup.md) | planned | With the direct encoding (sigma_epigenetic 0.01), does the warmup length have the same effect as with the hypernetwork? | |
| [neuron_hypernetwork](neuron_hypernetwork.md) | running | With a second indirect encoding (network grown neuron by neuron), do H(d) and H(m) decouple as with the hypernetwork (sigma 0, 0.05, 0.1)? | |
| [wall_death](wall_death.md) | planned | When robots that end on a wall die, how do coverage, H(d), H(m) and lineages change? | |
| [gene_flow](gene_flow.md) | running | Does panmictic recombination (uniform crossover, random pairing) prevent the radiation? | |
| [lifespan](lifespan.md) | running | How do coverage and variation depend on the lifespan (max_age 5, 9, 17, 33)? | |
| [assortative_mating](assortative_mating.md) | running | Does mating with ecological neighbours (local pairing, temperature 0.1, 0.01, 0.001) restore the radiation that panmictic gene flow prevents? | |
