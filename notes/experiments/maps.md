# maps

- **Config:** `configs/maps.yml`
- **Data:** `data/maps/map=<M>/`
- **Commit / jobs:** _on launch_
- **Dates:** created 2026-12-02
- **Status:** planned
- **Parent:** [baseline](baseline.md): only the map changes (the baseline itself is `standard`)

## Objective

See how the results of the baseline depend on the structure of the maze.

## Research question / hypotheses

- **Question:** do coverage, H(d), H(m) and the lineages after the opening differ between mazes?
- _Hypotheses: to be written before launch._

## Protocol

- **Setup:** identical to the baseline except `task.map`.
- **Swept:** `task.map` → `empty`, `snake`, `pointmaze`. 3 combos × 10 seeds (`--seeds 0-9`) = 30 runs.
- **Saved:** as in the baseline.
- **Fixed choices and why:**
  - `standard` is not repeated: compare with `data/baseline/`.
  - The robot starts at (0.15, 0.15) on all maps, so the warmup zone (radius 0.1 around it, 15 niches) is valid on all.
- **Metrics:** those of the baseline. Coverage is not directly comparable between maps if some niches are
  unreachable (walls).

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
