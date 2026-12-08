"""Coverage of the final niche against the number of samples per individual, seed 9, cluster 1 of generation 1000,
for events_coverage.py: data/baseline_short/events/cov_k_seed9.npz

    uv run python -m scripts.figures.coverage_samples
"""
import numpy as np
from scipy.spatial import cKDTree
from scripts.figures.fig4 import lineage_ancestors
from scripts.figures.species_distributions import Evaluator, labels_by_generation, sampled
from scripts.figures.species_map import K, RUN
from src.analysis.speciation import pooled_species
from src.experiment import load_run
run = load_run(RUN)
REF, C, MAX_MEMBERS = 1000, 1, 16
times = list(range(525, 1001, 25))
KS = [2 ** i for i in range(13)]
clusters = {t: pooled_species(run.dir, K, end=t) for t in times}
labels = {t: labels_by_generation(run, clusters[t], t) for t in times}
lineage = lineage_ancestors(run.genealogy, REF, np.flatnonzero(labels[REF][REF] == C), times[0] - K + 1)
centroids = np.asarray(run.load_checkpoint().repertoire.centroids); tree = cKDTree(centroids)
cells = lambda xy: tree.query(np.clip(xy, 0, 1))[1]
final = np.bincount(cells(clusters[REF]["descriptors"][clusters[REF]["labels"] == C]), minlength=len(centroids))
final = final / final.sum()
cov = lambda c: float(final[np.unique(c)].sum())
samples, ev, rng, sub = {}, Evaluator(run, 4096, "cov_individuals_4096.npz"), np.random.default_rng(0), np.random.default_rng(1)
out = np.zeros((len(times), len(KS), 2))      # median over individuals of coverage with k samples: dev, mut
for a, t in enumerate(times):
    if t == REF: cl = C
    else:
        f = np.concatenate([labels[t][g][lineage[g]] for g in range(t - K + 1, t + 1) if g in lineage]); f = f[f >= 0]
        cl = int(np.bincount(f).argmax())
    mem = sampled(run, labels[t], cl, t, samples)
    if len(mem) > MAX_MEMBERS: mem = [mem[i] for i in np.sort(rng.choice(len(mem), MAX_MEMBERS, False))]
    per = [tuple(cells(x) for x in ev([m], samples)) for m in mem]
    for b, k in enumerate(KS):
        reps = 1 if k == 4096 else 5
        for j in range(2):
            out[a, b, j] = np.median([np.mean([cov(p[j][sub.choice(4096, k, False)]) for _ in range(reps)]) for p in per])
    for gg in list(samples):
        if gg < t - K: del samples[gg]
np.savez("data/baseline_short/events/cov_k_seed9.npz", times=times, ks=KS, cov=out)
for a in (0, 6, 12, 19):
    print(times[a], " ".join(f"k={k}: {out[a, b, 0]:.2f}/{out[a, b, 1]:.2f}" for b, k in enumerate(KS) if k in (1, 8, 64, 512, 4096)))
