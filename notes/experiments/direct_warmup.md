# direct_warmup

- **Config:** `configs/direct_warmup.yml`
- **Data:** `data/direct_warmup/warmup=<W>/`
- **Commit / jobs:** _on launch_
- **Dates:** created 2026-12-08
- **Status:** planned
- **Parent:** [direct](direct.md) with sigma_epigenetic = 0.01, sweeping the warmup as [warmup](warmup.md)

## Objective

Check whether the effect of the warmup length seen with the hypernetwork ([warmup](warmup.md)) holds with a direct
encoding of the CTRNN.

## Research question / hypotheses

- **Question:** with the direct encoding, does a longer warmup change the expansion after the opening (speed, final
  coverage), H(d), H(m), JS(d, m) and the lineages in the same way as with the hypernetwork?
- _Hypotheses: to be written before launch._

## Protocol

- **Setup:** as [direct](direct.md) (policy `direct`, 32 neurons, development W + N(0, 0.01^2) on every weight),
  except `intervention.warmup`.
- **Swept:** `intervention.warmup` -> 500, 1000, 2000, 4000 (as [warmup](warmup.md)). 4 combos x 10 seeds (0-9) = 40
  runs.
- **Saved:** as the baseline (samples every 100 x 32, population every 10, genealogy, evaluation every 10, 32 x 64).
- **Fixed choices and why:**
  - sigma_epigenetic = 0.01: the developmental noise of this experiment, fixed.
  - 15,000 generations for all, as [warmup](warmup.md): the longest warmup leaves 11,000 after the opening.
  - warmup = 500 repeats the direct condition sigma_epigenetic = 0.01, so that all the conditions come from one config.
- **Metrics:** as [warmup](warmup.md), compared at equal generation and at equal time since the opening; and against
  [warmup](warmup.md) (hypernetwork) condition by condition.

## Results

_To fill in when the runs are done._

## Discussion

## Next steps
