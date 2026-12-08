"""JS divergence and coverage of the final niche over the 475 generations before each event (pooled and per
individual), for events_coverage.py: data/baseline_short/events/curves_seed<S>.json

    uv run python -m scripts.figures.event_curves S
"""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from scripts.figures.fig4 import MAX_MEMBERS, lineage_ancestors
from scripts.figures.species_distributions import Evaluator, labels_by_generation, sampled
from scripts.figures.species_map import K
from src.analysis.speciation import pooled_species
from src.experiment import load_run

OUT = "data/baseline_short/events"
SPAN, STEP = 475, 25
KS = (1, 2, 4, 8, 16, 32, 64)     # samples per member
EQUAL, REPS = 450, 20      # equal-size coverage: points per distribution, draws
# (seed, G, cluster, set)
EVENTS = [(0, 1000, 2, "warmup"), (1, 1000, 1, "warmup"), (1, 1000, 2, "warmup"), (2, 1000, 0, "warmup"),
          (3, 1000, 0, "warmup"), (3, 1000, 2, "warmup"), (4, 1000, 0, "warmup"), (4, 1000, 2, "warmup"),
          (4, 1000, 3, "warmup"), (5, 1000, 0, "warmup"), (5, 1000, 1, "warmup"), (5, 1000, 3, "warmup"),
          (5, 1000, 4, "warmup"), (6, 1000, 0, "warmup"), (6, 1000, 2, "warmup"), (6, 1000, 4, "warmup"),
          (7, 1000, 0, "warmup"), (7, 1000, 1, "warmup"), (7, 1000, 2, "warmup"), (7, 1000, 5, "warmup"),
          (8, 1000, 0, "warmup"), (8, 1000, 2, "warmup"), (8, 1000, 4, "warmup"), (9, 1000, 1, "warmup"),
          (9, 1000, 2, "warmup"),
          (0, 2000, 0, "later"), (1, 2500, 0, "later"), (1, 2500, 1, "later"), (2, 1250, 2, "later"),
          (2, 1250, 3, "later"), (9, 1500, 0, "later"), (9, 3250, 0, "later")]


def js(p, q):
    m = (p + q) / 2
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0))
    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def seed_curves(seed: int) -> list[dict]:
    events = [e for e in EVENTS if e[0] == seed]
    run = load_run(f"data/baseline_short/seed_{seed}")
    centroids = np.asarray(run.load_checkpoint().repertoire.centroids)
    tree = cKDTree(centroids)
    nd = lambda xy: np.bincount(tree.query(np.clip(xy, 0, 1))[1], minlength=len(centroids)) / len(xy)
    gens = sorted({t for _, G, _, _ in events for t in range(G - SPAN, G + 1, STEP)})
    clusters = {t: pooled_species(run.dir, K, end=t) for t in gens}
    labels = {t: labels_by_generation(run, clusters[t], t) for t in gens}
    evaluate, out = Evaluator(run), []
    for _, G, C, kind in events:
        last = max(g for g in range(G - K + 1, G + 1) if (labels[G][g] == C).any())
        lineage = lineage_ancestors(run.genealogy, last, np.flatnonzero(labels[G][last] == C), G - SPAN - K + 1)
        final = nd(clusters[G]["descriptors"][clusters[G]["labels"] == C])
        rng, samples, rows = np.random.default_rng(0), {}, []
        for t in range(G - SPAN, G + 1, STEP):
            if t == G:
                cluster = C
            else:
                f = np.concatenate([labels[t][g][lineage[g]] for g in range(t - K + 1, t + 1) if g in lineage])
                f = f[f >= 0]
                cluster = int(np.bincount(f).argmax()) if f.size else -1
            if cluster < 0:
                rows.append(dict(t=t))
                continue
            members = sampled(run, labels[t], cluster, t, samples)
            if len(members) > MAX_MEMBERS:
                members = [members[i] for i in np.sort(rng.choice(len(members), MAX_MEMBERS, False))]
            per = [evaluate([m], samples) for m in members]
            dev, mut = np.concatenate([d for d, _ in per]), np.concatenate([m for _, m in per])
            ind = np.array([[js(nd(d), final), js(nd(m), final)] for d, m in per])
            realized = clusters[t]["descriptors"][clusters[t]["labels"] == cluster]
            reached = lambda xy: np.bincount(tree.query(np.clip(xy, 0, 1))[1], minlength=len(centroids)) > 0
            cov = lambda xy: float(final[reached(xy)].sum())
            sub = np.random.default_rng(t)
            n = min(EQUAL, len(realized))
            equal = {k: np.mean([cov(x[sub.choice(len(x), n, False)]) for _ in range(REPS)])
                     for k, x in (("realized", realized), ("dev", dev), ("mut", mut))}
            # matched: the members themselves vs one development / mutant of each (same individuals, one point each)
            own = np.array([samples[g].repertoire.descriptors[i] for g, i in members])
            one = lambda xs: np.stack([x[sub.integers(len(x))] for x in xs])
            matched = dict(own=cov(own), dev=np.mean([cov(one([d for d, _ in per])) for _ in range(REPS)]),
                           mut=np.mean([cov(one([m for _, m in per])) for _ in range(REPS)]))
            # coverage with k samples per member: pooled over the members, and median over individuals
            per_k = {}
            for k in KS:
                pick = lambda x: x[sub.choice(len(x), k, False)]
                per_k[k] = dict(
                    pooled_dev=np.mean([cov(np.concatenate([pick(d) for d, _ in per])) for _ in range(5)]),
                    pooled_mut=np.mean([cov(np.concatenate([pick(m) for _, m in per])) for _ in range(5)]),
                    ind_dev=float(np.median([np.mean([cov(pick(d)) for _ in range(5)]) for d, _ in per])),
                    ind_mut=float(np.median([np.mean([cov(pick(m)) for _ in range(5)]) for _, m in per])))
            rows.append(dict(cov_matched=matched, cov_k=per_k,
                             cov_dev=cov(dev), cov_mut=cov(mut), cov_equal=equal, cov_equal_n=n,
                             ind_cov_dev=[cov(d) for d, _ in per], ind_cov_mut=[cov(m) for _, m in per],
                             t=t, cluster=cluster, size=len(realized), members=len(members),
                             realized=js(nd(realized), final), dev=js(nd(dev), final), mut=js(nd(mut), final),
                             ind_dev=ind[:, 0].tolist(), ind_mut=ind[:, 1].tolist()))
            for g in list(samples):
                if g < t - K:
                    del samples[g]
        evaluate.save()
        out.append(dict(seed=seed, G=G, cluster=C, set=kind, rows=rows))
        print(f"seed {seed} event G={G} cluster {C} done", flush=True)
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1])
    result = seed_curves(seed)
    with open(f"{OUT}/curves_seed{seed}.json", "w") as f:
        json.dump(result, f)
