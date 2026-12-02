# <experiment name>

- **Config:** `configs/<xx>/<cfg>.yml`
- **Data:** `data/<xx>/<cfg>/`
- **Commit / jobs:** `<commit>` · job `<id>` (seeds `<range>`)
- **Dates:** created YYYY-MM-DD · results YYYY-MM-DD
- **Status:** todo | planned | running | done | abandoned
- **Parent:** <the experiment / baseline this starts from, and what changes>

## Objective

What we want to learn or produce, in one or two sentences.

## Research question / hypotheses

- **Question:** …
- **H1:** … (what result would support it, and what would refute it)
- **H2:** …

## Protocol

- **Setup:** repertoire, policy, task, mutation and intervention, relative to the parent (only the differences).
- **Swept:** factor → values (number of combos × seeds = runs).
- **Saved:** sample size and period, evaluation period, checkpoints.
- **Fixed choices and why:** each non-obvious choice with its reason.
- **Metrics:** what we compare (e.g. coverage, H(d), H(m), JS divergence, genetic diversity, lineages).

## Results

_To fill in when the runs are done._

Table of the metrics per condition (mean ± std or median [min, max] over seeds), plus links to figures.

## Discussion

- Answer to the question; which hypotheses hold.
- Surprises, failures, caveats (seeds that failed, interrupted runs, …).

## Next steps

- …
