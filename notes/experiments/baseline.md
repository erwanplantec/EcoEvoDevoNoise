# baseline

- **Config:** `configs/baseline.yml`
- **Data:** `data/baseline/`
- **Commit / jobs:** `e6ad005` · job `10004` on `real` (seeds 0-9)
- **Dates:** created 2026-12-02
- **Status:** running
- **Parent:** none. Redo of the old W&B group `9lkotdaj` (May 2026), with the ageing fix

## Objective

Reference run for all the experiments to be redone: MAP-Elites with mortality, on policies whose
development is stochastic, starting from a small viable zone that opens at generation 500. Every
other experiment changes one factor of this config.

## Research question / hypotheses

- **Question:** descriptive. How do coverage, the developmental distribution H(d) and the mutational
  distribution H(m) evolve in the warmup and after the zone opens?
- **H1 (effect of the ageing fix):** with newborns no longer deleted (see below), coverage at
  generation 14,500 is higher than in the old group (0.690 ± 0.047 over 10 seeds). Refuted if it is
  equal or lower. This is not a reproduction test: the rule, the code and the seeds all differ.

## Protocol

- **Setup:**
  - Policy: `hypernet`, z ~ N(0, 0.05²) in 2 dimensions → deconvolutional network → 32×32 CTRNN
    weights. z is redrawn at each development, so one genotype gives a distribution of behaviours.
  - Task: Kheperax `standard` map, 500 steps, 5 front lasers, energy fitness, descriptor = final
    position. No action, initial-heading or fitness noise.
  - Repertoire: `me`, 512 CVT niches, `max_age` 5. N = 4096, K = 1, 1024 initial genotypes.
  - Mutation: Gaussian, σ = 0.03 on all parameters.
  - Warmup: until generation 500 only niches within 0.1 of (0.15, 0.15) are viable.
- **Swept:** nothing. 1 combo × 10 seeds (`--seeds 0-9`) = 10 runs.
- **Saved:** whole population every 10 generations (genotypes projected to 128 dims) and parentage at
  every generation, for clustering and lineages; 32 full individuals every 100 generations; metrics and evaluation
  (32 genotypes × 64) every 10; last full checkpoint (every 500).
- **Fixed choices and why:**
  - All settings that affect evolution are those of `9lkotdaj`, except `max_age` (below); constructor
    defaults are only written out.
  - Evaluation every 10 generations: one evaluation costs as many rollouts as one generation.
  - 10 seeds as before, but new random keys: the comparison is statistical, not seed by seed.
- **Metrics:** coverage, qd_score, avg_fitness, `d:B:H_128 (avg)` (H(d)), `m:B:H_128 (avg)` (H(m)),
  `Djs_md_128 (avg)`, `avg_genetic_distance`, `avg_phenotypic_distance` (developed networks of the
  occupants), genetic diversity across samples.
  `avg_phenotypic_distance` is on the whole developed network (W, b, tau): in the old `9lkotdaj`
  checkpoints, tau makes up 99.8% of the squared distance, so it mostly reflects the time constants.

### Reference values from the old runs

Last saved checkpoint of each seed (mean ± std over 10 seeds). It is not the end of the run: the old
code saved at generation 14,483 of 15,000 (99,498 of 100,000).

| Group | Generation | Coverage | Mean fitness of the occupied niches |
|---|---|---|---|
| `9lkotdaj` | 14,483 | 0.690 ± 0.047 | -0.0096 ± 0.0021 |
| `u9wuc8t3` (same config, 100k generations) | 99,498 | 0.719 ± 0.035 | -0.0071 ± 0.0007 |

### Ageing fix (`MapElitesRepertoire.add`, 2026-12-02)

The old code tested expiry on the age of the *previous* content of the niche
(`self.genotype_infos.age > max_age`), after inserting the new individuals. So:
- an offspring that took a niche in the generation its occupant expired was deleted with it;
- a niche that had just expired still stored the old age, so an offspring entering it in the next
  generation was deleted too.

In the old `9lkotdaj` checkpoints (5120 niches over 10 seeds), 7.2% of all niches are empty because a
newborn was deleted this way (empty, age 1) and 8.3% have just expired (empty, age 6).

The test now uses the updated ages (`new_ages > max_age`), so newborns (age 1) are spared. Occupants are
also compared after the +1, so `max_age` is now the oldest age present in the repertoire. The old
`max_age: 4` let individuals reach age 5: **old `max_age: n` = new `max_age: n + 1`** for the same
lifespan, hence 5 here. All the old runs with `max_age` are affected by the deletion of newborns.

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
