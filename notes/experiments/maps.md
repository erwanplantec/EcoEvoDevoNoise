# maps

- **Config:** `configs/maps.yml`
- **Data:** `data/maps/map=<M>/`
- **Commit / jobs:** `87fd448` · job `10349` on `real` (seeds 0-9)
- **Dates:** created 2026-12-02
- **Status:** running
- **Parent:** [baseline](baseline.md): only the map changes (the baseline itself is `standard`, not quad)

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
  - No quad mazes (`make_quad: false`).
  - The warmup zone is around the start position (`intervention.center: "start"`), (0.15, 0.15) on all maps as in the
    baseline: 15 niches.
- **Metrics:** those of the baseline. Coverage is not directly comparable between maps if some niches are
  unreachable (walls).

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
