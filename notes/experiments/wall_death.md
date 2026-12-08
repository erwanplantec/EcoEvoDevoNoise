# wall_death

- **Config:** `configs/wall_death.yml`
- **Data:** `data/wall_death/wall_death=<false|true>/`
- **Commit / jobs:** _not launched_
- **Dates:** created 2026-12-08
- **Status:** planned
- **Parent:** [baseline](baseline.md): only `task.wall_death` changes

## Objective

Measure what the individuals that end up stuck against a wall contribute to the dynamics, by making them unviable.

## Research question / hypotheses

- **Question:** when robots that end on a wall die (fitness -inf, never added to the repertoire), how do coverage,
  the expansion through the maze, the developmental and mutational distributions (H(d), H(m), Djs) and the
  lineages change?
- _Hypotheses (draft, to check before launch):_
  - **H1:** lower coverage, mostly the niches along the walls (in the baseline, about 21% of the final repertoire of
    baseline_long seed 0 ends on a wall), and slower expansion if corridors are crossed by wall-following lineages.
  - **H2:** H(m) and H(d) are selected down: genotypes whose mutants or developments often hit a wall leave fewer
    viable offspring, so lineages that keep away from walls (robust ones) win.

## Protocol

- **Setup:** baseline, plus `task.wall_death`: a robot that touches a wall at the end of the rollout (in kheperax a
  robot that touches a wall stays stuck, so: touched one at any time) gets fitness -inf and descriptor
  `wall_descriptor` = (0, 0). MAP-Elites never adds an individual with fitness -inf.
- **Swept:** `task.wall_death` → false, true. 2 combos × 10 seeds (`--seeds 0-9`) = 20 runs.
- **Saved:** as in the baseline (population every 10 generations, parentage at every generation, 32 full
  individuals every 100, metrics and evaluation every 10, last checkpoint).
- **Fixed choices and why:**
  - false repeats the baseline in the same config (same code, same seeds = same initial keys).
  - Descriptor (0, 0) for the dead: out of reach of a living robot (a disk, it would touch the walls), so dead
    individuals are told apart in the distributions (they all fall in that corner's cell).
- **Metrics:** those of the baseline. Dead mutants / developments count in the d: / m: distributions (at (0, 0));
  the fitness columns of the evaluation metrics are then -inf: compare the fraction of dead instead.

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
