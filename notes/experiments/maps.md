# maps

- **Config:** `configs/maps.yml`
- **Data:** `data/maps/map=<M>_make_quad=<true|false>/`
- **Commit / jobs:** _on launch_
- **Dates:** created 2026-12-02
- **Status:** planned
- **Parent:** [baseline](baseline.md): only the map changes (the baseline itself is `standard`, not quad)

## Objective

See how the results of the baseline depend on the structure of the maze.

## Research question / hypotheses

- **Question:** do coverage, H(d), H(m) and the lineages after the opening differ between mazes, and between a maze and its quad version?
- _Hypotheses: to be written before launch._

## Protocol

- **Setup:** identical to the baseline except `task.map` and `task.make_quad` (maze mirrored into 4 quadrants on
  [-1, 1]², robot starting at the center; positions are rescaled to [0, 1]² for the descriptor).
- **Swept:** `task.map` → `standard`, `empty`, `snake`, `pointmaze`; `task.make_quad` → true, false; without
  (`standard`, false), which is the baseline. 7 combos × 10 seeds (`--seeds 0-9`) = 70 runs.
- **Saved:** as in the baseline.
- **Fixed choices and why:**
  - `standard` without quad is not repeated: compare with `data/baseline/`.
  - The warmup zone follows the start position (`intervention.center: "start"`): (0.15, 0.15) without quad, 15 niches;
    (0, 0) with quad, i.e. (0.5, 0.5) in descriptor space, 17 niches.
  - `width` (0.1) and `nb_centroids` (512) are the same with quad, in descriptor space. The quad maze is 2× wider, so
    in maze units the zone has radius 0.2 and each niche covers a 4× larger area. `max_steps` is also unchanged.
- **Metrics:** those of the baseline. Coverage is not directly comparable between maps if some niches are
  unreachable (walls).

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
