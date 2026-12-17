"""Numbers and tests of the first results section (expansion, diversification, partial radiations):
plots/stats/expansion.md (also printed).

    uv run python -m scripts.stats_expansion

Every value is computed here from the runs in data/; nothing is typed in by hand.

Expansion (data/baseline, 15k generations, 10 seeds): coverage = fraction of occupied niches (metrics.jsonl).
Species (data/baseline): HDBSCAN clusters of the population record (species.npz, min cluster size 10, as in fig 2C),
smoothed as in scripts/figures/species.py; net speciation rate from `speciation_rate` (same smoothing).
Outcomes (all conditions): final coverage (generation FINAL), and the occupancy of the two regions of
`beyond_corridor` (scripts/figures/counterfactual_matrices.py): `right` (upper-right chamber) and `top` (top corridor),
as the fraction of their niches (CVT centroids inside the region) holding an occupant, averaged over the population
records of the last WINDOW generations.
Outcome classes, from the region occupancy: "no region" (right < REGION_MIN: nothing beyond the corridor), "right
only" (right >= REGION_MIN, top < REGION_MIN), "both".
Conditions: two-sided Mann-Whitney U test of the final coverage against the baseline (scipy).
Partition: (1) D_JS (bits) between the pooled realised distributions of species (`b`, off the diagonal, mean over
species pairs; scripts/figures/species_interactions.py on data/baseline_long, same evolution settings as data/baseline,
recorded every 500); (2) data/baseline_short at generation 5000: species of the last 50 generations clustered together
(`pooled_species`, as fig 2E / scripts/figures/species_niches.py), share of the individuals of each niche belonging to
its dominant species, and effective number of species per niche (exp of the Shannon entropy of the shares).
"""
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from src.analysis.speciation import load_species, smooth, speciation_rate
from src.log import read_metrics, saved_gens

DATA = Path("data")
OUT = Path("plots/stats/expansion.md")
FINAL = 15_000
WARMUP = 500
WINDOW = 50                     # generations of population records averaged for the region occupancy
MIN_CLUSTER_SIZE = 10
SIGMA_COUNT, SIGMA_RATE = 50, 200       # as scripts/figures/species.py
REGION_MIN = 0.1               # fraction of a region's niches occupied, to count it as reached
SHORT_GEN, SHORT_K = 5000, 50
CONDITIONS = {                  # label: folder (baseline first: reference of the tests)
    "baseline": "baseline",
    **{f"sigma_D={s}": f"epigenetic_noise/sigma={s}" for s in ("0.0", "0.001", "0.01", "0.1", "0.5")},
    **{f"warmup={w}": f"warmup/warmup={w}" for w in (1000, 2000, 4000)},
    **{f"fitness={f}": f"fitness/fitness={f}" for f in ("rand_normal", "rand_lognormal", "target", "flat")},
    **{f"direct, warmup={w}": f"direct_warmup/warmup={w}" for w in (500, 1000, 2000, 4000)},
}


def seeds(folder: str) -> list[Path]:
    return sorted((DATA / folder).glob("seed_*"), key=lambda p: int(p.name[5:]))


def coverage_curve(run: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = [r for r in read_metrics(run) if "coverage" in r]
    return np.array([r["step"] for r in rows]), np.array([r["coverage"] for r in rows])


def centroids() -> np.ndarray:
    """CVT centroids of the baseline (identical across configs with 512 niches, up to ~1e-7)."""
    from src.experiment import load_run
    return np.asarray(load_run(seeds("baseline")[0]).load_checkpoint().repertoire.centroids)


def region_masks(c: np.ndarray) -> dict[str, np.ndarray]:
    x, y = c[:, 0], c[:, 1]
    right = (x > 0.25) & (y > 0.25 + (1 - x) * 0.3 / 0.565)
    top = y > np.where(x < 0.25, 0.8 - 0.05 * x / 0.25, 0.75 + 0.125 * (x - 0.25) / 0.41)
    return {"right": right, "top": top}


def region_occupancy(run: Path, masks: dict[str, np.ndarray], end: int = FINAL) -> dict[str, float]:
    """Fraction of the niches of each region occupied, mean over the population records in (end - WINDOW, end]."""
    folder, occ = run / "population", []
    for last in saved_gens(folder):
        if last <= end - WINDOW:
            continue
        with np.load(folder / f"gen-{last}.npz") as f:
            keep = (f["gens"] > end - WINDOW) & (f["gens"] <= end)
            occ.append(f["occupied"][keep])
        if last >= end:
            break
    occ = np.concatenate(occ)
    return {k: float(occ[:, m].mean()) for k, m in masks.items()}


def ms(v) -> str:
    v = np.asarray(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f} [{v.min():.3f}, {v.max():.3f}] (n = {len(v)})"


def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    # --- expansion --------------------------------------------------------------------------------------------------
    say("## Expansion (data/baseline)")
    curves = [coverage_curve(r) for r in seeds("baseline")]
    gens = curves[0][0]
    cov = np.stack([c for g, c in curves if np.array_equal(g, gens)])
    say(f"seeds: {len(cov)}; generations logged every {gens[1] - gens[0]}")
    for g in (WARMUP, 600, 1000, 2000, 3000, 5000, 10_000, FINAL):
        i = np.flatnonzero(gens == g)
        if len(i):
            say(f"- coverage at {g}: {ms(cov[:, i[0]])}")
    mean, final = cov.mean(0), cov[:, gens == FINAL][:, 0].mean()
    for frac in (0.5, 0.9, 0.95):
        say(f"- first generation where the mean coverage reaches {frac:.0%} of its final value: "
            f"{gens[np.argmax(mean >= frac * final)]}")

    # --- species ----------------------------------------------------------------------------------------------------
    say("\n## Species (data/baseline, min cluster size 10)")
    sp = [load_species(r, MIN_CLUSTER_SIZE) for r in seeds("baseline")]
    sg = sp[0]["gens"]
    counts = np.stack([s["n_species"] for s in sp])
    sm = smooth(sg, counts, SIGMA_COUNT, WARMUP - 1)
    for g in (WARMUP - 10, 1000, 2000, 5000, 10_000, sg[-1]):
        i = np.flatnonzero(sg == g)
        if len(i):
            say(f"- species at {g} (raw): {ms(counts[:, i[0]])}; smoothed: {ms(sm[:, i[0]])}")
    rate = speciation_rate(sg, counts, SIGMA_RATE, WARMUP - 1)
    kept = sg <= sg[-1] - 2 * SIGMA_RATE
    r, rg = rate[:, kept], sg[kept]
    peak = rg[np.argmax(r, 1)]
    say(f"- net speciation rate (/100 gen.): peak per seed at generation {ms(peak)}; peak value {ms(r.max(1))}")
    say(f"- peak of the mean rate: generation {rg[np.argmax(r.mean(0))]}, value {r.mean(0).max():.3f}")
    for a, b in ((2000, 5000), (5000, 10_000), (10_000, int(rg[-1]))):
        m = (rg >= a) & (rg <= b)
        say(f"- mean rate over [{a}, {b}]: per seed {ms(r[:, m].mean(1))}; "
            f"seeds with a positive mean: {(r[:, m].mean(1) > 0).sum()}/{len(r)}")

    # --- outcomes and conditions ------------------------------------------------------------------------------------
    say(f"\n## Final coverage and occupancy of the regions beyond the corridors (generation {FINAL})")
    masks = region_masks(centroids())
    say(f"niches per region: " + ", ".join(f"{k} {m.sum()}" for k, m in masks.items()))
    say("\n| condition | seed | coverage | right | top |\n|---|---|---|---|---|")
    table, base = {}, None
    for label, folder in CONDITIONS.items():
        rows = []
        for run in seeds(folder):
            g, c = coverage_curve(run)
            if FINAL not in g:
                print(f"skipped, not at generation {FINAL}: {run}")
                continue
            rows.append((int(run.name[5:]), float(c[g == FINAL][-1]), region_occupancy(run, masks)))
        table[label] = rows
        for s, c, occ in rows:
            say(f"| {label} | {s} | {c:.3f} | {occ['right']:.2f} | {occ['top']:.2f} |")

    say("\n## Conditions: final coverage, Mann-Whitney U (two-sided) against the baseline")
    say("\n| condition | coverage | U | p |\n|---|---|---|---|")
    base = [c for _, c, _ in table["baseline"]]
    for label, rows in table.items():
        v = [c for _, c, _ in rows]
        if not v:
            continue
        if label == "baseline":
            say(f"| {label} | {ms(v)} | | |")
            continue
        u, p = mannwhitneyu(v, base, alternative="two-sided")
        say(f"| {label} | {ms(v)} | {u:.1f} | {p:.2g} |")

    say("\n## Indirect vs direct encoding at each warmup (Mann-Whitney U, two-sided)")
    for w in (500, 1000, 2000, 4000):
        ind = [c for _, c, _ in table["baseline" if w == 500 else f"warmup={w}"]]
        dir_ = [c for _, c, _ in table[f"direct, warmup={w}"]]
        u, p = mannwhitneyu(ind, dir_, alternative="two-sided")
        say(f"- warmup {w}: indirect {ms(ind)}; direct {ms(dir_)}; U = {u:.1f}, p = {p:.2g}")

    say(f"\n## Outcome classes (region reached: occupancy >= {REGION_MIN})")
    say("\n| condition | no region | right only | both | coverage range: no region / right only / both |\n|---|---|---|---|---|")
    classes = {}
    for label, rows in table.items():
        cls = {"no region": [], "right only": [], "both": []}
        for _, c, occ in rows:
            k = ("no region" if occ["right"] < REGION_MIN else
                 "right only" if occ["top"] < REGION_MIN else "both")
            cls[k].append(c)
        classes[label] = cls
        rng = " / ".join(f"[{min(v):.2f}, {max(v):.2f}]" if v else "-" for v in cls.values())
        say(f"| {label} | " + " | ".join(str(len(v)) for v in cls.values()) + f" | {rng} |")
    pooled = {k: sum((c[k] for c in classes.values()), []) for k in ("no region", "right only", "both")}
    for k, v in pooled.items():
        say(f"- all conditions, {k}: {len(v)} runs, coverage {ms(v) if len(v) > 1 else v}")
    dev = {k: v for k, v in classes.items() if not k.startswith("direct")}     # conditions of the paper's paragraph
    say(f"- developmental network only ({sum(len(x) for c in dev.values() for x in c.values())} runs):")
    for k in ("no region", "right only", "both"):
        v = sum((c[k] for c in dev.values()), [])
        say(f"  - {k}: {len(v)} runs, coverage [{min(v):.3f}, {max(v):.3f}], below 0.5: {sum(x < .5 for x in v)}, "
            f"above 0.75: {sum(x > .75 for x in v)}")
    say(f"- runs with top >= {REGION_MIN} but right < {REGION_MIN}: "
        f"{sum(1 for rows in table.values() for _, _, o in rows if o['top'] >= REGION_MIN and o['right'] < REGION_MIN)}")

    allc = np.sort([c for rows in table.values() for _, c, _ in rows])
    say(f"\n## All runs pooled: {len(allc)} final coverages, sorted")
    say(", ".join(f"{c:.2f}" for c in allc))
    gaps = np.diff(allc)
    say("largest gaps between consecutive values: " +
        "; ".join(f"{allc[i]:.3f} -> {allc[i + 1]:.3f}" for i in np.argsort(-gaps)[:5]))

    # --- partition --------------------------------------------------------------------------------------------------
    say("\n## Partition: D_JS between the pooled realised distributions of species (data/baseline_long)")
    from scripts.figures.species_interactions import summary
    js = {}
    for run in seeds("baseline_long"):
        f = run / "species_interaction_matrices.npz"
        if not f.exists():
            continue
        with np.load(f) as d:
            m = {k: d[k] for k in d.files}
        js[run.name] = (m["gens"], summary(m)["b"])
    for g in (1000, 1500, 2000, 5000, 15_000, 100_000):
        v = [b[np.flatnonzero(gg == g)[0]] for gg, b in js.values() if g in gg]
        v = [x for x in v if np.isfinite(x)]
        if v:
            say(f"- generation {g}: {ms(v)}")

    say(f"\n## Partition: dominant species per niche (data/baseline_short, generation {SHORT_GEN}, last {SHORT_K} gen.)")
    from scipy.spatial import cKDTree
    from src.analysis.speciation import pooled_species
    tree = cKDTree(centroids())
    dom, eff, nsp = [], [], []
    for run in seeds("baseline_short"):
        d = pooled_species(run, SHORT_K, MIN_CLUSTER_SIZE, end=SHORT_GEN)
        lab, kept = d["labels"], d["labels"] >= 0
        counts = np.zeros((tree.n, lab.max() + 1), int)
        np.add.at(counts, (tree.query(d["descriptors"][kept])[1], lab[kept]), 1)
        total = counts.sum(1)
        used = total > 0
        shares = counts[used] / total[used, None]
        dom.append(counts.max(1).sum() / total.sum())
        eff.append(np.exp(-(shares * np.log(np.where(shares > 0, shares, 1))).sum(1)).mean())
        nsp.append(lab.max() + 1)
        say(f"- {run.name}: species {nsp[-1]}, individuals in no species {(~kept).mean():.2f}, "
            f"dominant share (weighted) {dom[-1]:.3f}, effective species per niche {eff[-1]:.3f}")
    say(f"- all seeds: species {ms(nsp)}; dominant share {ms(dom)}; effective species per niche {ms(eff)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
