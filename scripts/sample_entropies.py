"""Developmental / mutational entropy of every individual of the samples record of a run: <run>/sample_entropies.npz.

    uv run python -m scripts.sample_entropies data/<xx>/<cfg>/[<combo>/]seed_<N> [--n-evals 64] [--batch 512]

Individuals: (birth generation, niche) from the genealogy record (an individual sampled at several generations is
evaluated once). For each, N_EVALS developments (developmental distribution D) and N_EVALS mutants developed once
(mutational distribution M) with the run's own developmental noise and mutation strength (kernel of
src/analysis/noise_counterfactual.py, same random numbers for D and M), binned on the 128 CVT cells: entropies H(D),
H(M) and JS(D, M) in bits. Also its genotype projected as in the population record (for PCA with it).
Arrays of the npz:
    per individual   birth, niche, descriptor, fitness, H_dev, H_mut, JS_dm, projection (float16)
    per sample row   sample_gen, sample_individual (index of the individual): who was sampled at which generation
Resumes from <run>/sample_entropies.partial.npz (saved every --save-every generations).
"""
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from src.analysis.noise_counterfactual import entropy_bits, js_bits, make_kernel, original_values
from src.experiment import load_run, make_algo
from src.qd.record import project_genotypes

OUT = "sample_entropies.npz"
PARTIAL = "sample_entropies.partial.npz"
PER_INDIVIDUAL = ("birth", "niche", "descriptor", "fitness", "H_dev", "H_mut", "JS_dm", "projection")


def births(genealogy: dict) -> np.ndarray:
    """(generations, niches) birth generation of the occupant."""
    parent = genealogy["parent"]
    out = np.zeros(parent.shape, int)
    for t in range(1, len(parent)):
        out[t] = np.where(parent[t] >= 0, t, out[t - 1])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--n-evals", type=int, default=64)
    p.add_argument("--batch", type=int, default=512, help="individuals per call (2 distributions each)")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--key", type=int, default=0)
    p.add_argument("--until", type=int, default=None, help="last generation (tests)")
    args = p.parse_args()

    run = load_run(args.run)
    if (run.dir / OUT).exists():
        print(f"{run.dir / OUT} exists")
        return
    birth = births(run.genealogy)
    _, mutation_fn, _ = make_algo(run.config)
    kernel = make_kernel(run.experiment, mutation_fn, args.n_evals)
    dim = run.config.get("population", {}).get("projection_dim", 128)
    project = jax.jit(lambda g: project_genotypes(g, dim))

    data = {k: [] for k in PER_INDIVIDUAL}
    sample_gen, sample_individual, index, done_gens = [], [], {}, -1
    if (run.dir / PARTIAL).exists():
        with np.load(run.dir / PARTIAL) as f:
            data = {k: list(f[k]) for k in PER_INDIVIDUAL}
            sample_gen, sample_individual = list(f["sample_gen"]), list(f["sample_individual"])
            done_gens = int(f["done_gens"])
        index = {(int(b), int(n)): i for i, (b, n) in enumerate(zip(data["birth"], data["niche"]))}
        print(f"resuming after generation {done_gens}: {len(index)} individuals")

    buffer = []         # (individual index, genotype, descriptor, s_d0) waiting for evaluation

    def flush():
        if not buffer:
            return
        n = len(buffer)
        rows = buffer + [buffer[-1]] * (args.batch - n)                      # fixed shape: one compilation
        genotypes = jax.tree.map(lambda *x: jnp.stack(x), *[r[1] for r in rows])
        descriptors = jnp.asarray(np.stack([r[2] for r in rows]))
        sd = np.array([r[3] for r in rows], np.float32)
        keys = jax.vmap(lambda i: jr.fold_in(jr.key(args.key), i))(jnp.array([r[0] for r in rows]))
        both = lambda x: jnp.concatenate([x, x])                            # D (s_m = 0), then M (s_m = s_m0)
        counts = np.asarray(kernel(jax.tree.map(both, genotypes), both(jnp.asarray(sd)),
                                   jnp.concatenate([jnp.zeros(len(rows)), jnp.full(len(rows), sm0)]),
                                   both(keys), both(descriptors)))
        dev, mut = counts[:n], counts[len(rows):len(rows) + n]
        for i, (j, *_) in enumerate(buffer):
            data["H_dev"][j], data["H_mut"][j] = entropy_bits(dev[i]), entropy_bits(mut[i])
            data["JS_dm"][j] = js_bits(dev[i], mut[i])
        proj = np.asarray(project(genotypes))[:n].astype(np.float16)
        for i, (j, *_) in enumerate(buffer):
            data["projection"][j] = proj[i]
        buffer.clear()

    def save(path, done):
        np.savez_compressed(path, **{k: np.array(v) for k, v in data.items()}, sample_gen=np.array(sample_gen),
                            sample_individual=np.array(sample_individual), done_gens=done)

    start = time.time()
    sm0 = None
    for gen in run.samples:
        if gen <= done_gens:
            continue
        if args.until is not None and gen > args.until:
            break
        state = run.load_sample(gen)
        r = state.repertoire
        alive = np.flatnonzero(np.isfinite(r.fitnesses))
        if sm0 is None:
            _, sm0 = original_values(run.config, run.experiment.policy, jax.tree.map(lambda x: x[:1], r.genotypes))
        sd0, _ = original_values(run.config, run.experiment.policy, r.genotypes)
        for i in alive:
            key = (int(birth[gen, r.niche_ids[i]]), int(r.niche_ids[i]))
            if key not in index:
                index[key] = len(data["birth"])
                for k, v in zip(PER_INDIVIDUAL, (key[0], key[1], r.descriptors[i], r.fitnesses[i], None, None,
                                                 None, None)):
                    data[k].append(v)
                buffer.append((index[key], jax.tree.map(lambda x: x[i], r.genotypes), r.descriptors[i], sd0[i]))
                if len(buffer) == args.batch:
                    flush()
            sample_gen.append(gen)
            sample_individual.append(index[key])
        if gen % args.save_every == 0:
            flush()
            save(run.dir / PARTIAL, gen)
            print(f"generation {gen}: {len(index)} individuals, {time.time() - start:.0f} s", flush=True)
    flush()
    save(run.dir / OUT, gen)
    (run.dir / PARTIAL).unlink(missing_ok=True)
    print(f"done: {len(index)} individuals, {len(sample_gen)} sample rows, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
