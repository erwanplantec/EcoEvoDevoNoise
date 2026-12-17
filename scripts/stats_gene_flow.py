"""Gene flow and assortative mating vs the baseline, at generation 15000 -> plots/stats/gene_flow.md.

    uv run python -m scripts.stats_gene_flow

Final coverage, outcome (regions beyond the corridors reached, occupancy >= REGION_MIN, as scripts/stats_expansion.py:
complete = both regions), two-sided Mann-Whitney U of the final coverage against the baseline and against gene flow
(random pairing). Species at the last generation (species.npz, min cluster size 10) when computed
(uv run python -m src.analysis.speciation data/gene_flow data/assortative_mating).
"""
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from scripts.stats_expansion import (FINAL, MIN_CLUSTER_SIZE, REGION_MIN, centroids, coverage_curve, ms, region_masks,
                                     region_occupancy, seeds)
from src.analysis.speciation import load_species

CONDITIONS = {
    "baseline (no crossover)": "baseline",
    "gene flow (random pairing)": "gene_flow",
    **{f"assortative, T={t}": f"assortative_mating/temperature={t}" for t in ("0.1", "0.01", "0.001")},
}


def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    masks = region_masks(centroids())
    table = {}
    say(f"## Per run, generation {FINAL}\n\n| condition | seed | coverage | right | top | outcome | species |\n|---|---|---|---|---|---|---|")
    for label, folder in CONDITIONS.items():
        rows = []
        for run in seeds(folder):
            g, c = coverage_curve(run)
            if FINAL not in g:
                print(f"skipped, not at generation {FINAL}: {run}")
                continue
            occ = region_occupancy(run, masks)
            out = "partial" if occ["right"] < REGION_MIN else "almost complete" if occ["top"] < REGION_MIN else "complete"
            try:
                sp = load_species(run, MIN_CLUSTER_SIZE)
                n_sp = int(sp["n_species"][sp["gens"] <= FINAL][-1])
            except (FileNotFoundError, KeyError):
                n_sp = None
            rows.append(dict(seed=int(run.name[5:]), cov=float(c[g == FINAL][-1]), out=out, sp=n_sp, **occ))
            r = rows[-1]
            say(f"| {label} | {r['seed']} | {r['cov']:.3f} | {r['right']:.2f} | {r['top']:.2f} | {out} | {n_sp} |")
        table[label] = rows

    say(f"\n## Summary (complete: both regions beyond the corridors reached, occupancy >= {REGION_MIN})")
    say("\n| condition | coverage | complete / almost / partial | species | vs baseline: U, p | vs gene flow: U, p |"
        "\n|---|---|---|---|---|---|")
    base = [r["cov"] for r in table["baseline (no crossover)"]]
    gf = [r["cov"] for r in table["gene flow (random pairing)"]]
    for label, rows in table.items():
        v = [r["cov"] for r in rows]
        n = {k: sum(r["out"] == k for r in rows) for k in ("complete", "almost complete", "partial")}
        sp = [r["sp"] for r in rows if r["sp"] is not None]
        test = lambda ref: "" if ref is v else "U = %.1f, p = %.2g" % mannwhitneyu(v, ref, alternative="two-sided")
        say(f"| {label} | {ms(v)} | {n['complete']} / {n['almost complete']} / {n['partial']} | "
            f"{ms(sp) if len(sp) > 1 else '-'} | {test(base)} | {'' if label.startswith('baseline') else test(gf)} |")
    for label, rows in table.items():
        done = [r for r in rows if r["out"] == "complete"]
        if done and not label.startswith("baseline"):
            say(f"- {label}, complete runs: " + ", ".join(f"seed {r['seed']} (coverage {r['cov']:.2f}, species {r['sp']})" for r in done))

    out = Path("plots/stats/gene_flow.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
