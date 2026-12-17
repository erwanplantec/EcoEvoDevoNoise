"""Counterfactual distributions over time (src/analysis/noise_counterfactual.py): for the sampled genotypes of every
`--every` generations, the developmental / mutational distributions under a grid of developmental noises and mutation
strengths (factors of the run's own values).

    uv run python -m scripts.counterfactual data/<xx>/<cfg>[/<combo>][/seed_<N>] [--seeds 0-4] [--every 100]
        [--gens G ...] [--dev 0 0.1 0.2 0.5 1 2 5 10] [--mut 0 0.1 0.2 0.5 1 2 5 10] [--grid MIN MAX N]
        [--n-evals 64] [--size 32] [--batch 256] [--dev-ref 0.05]
    uv run python -m scripts.counterfactual data/<xx>/<cfg> --list             # runs and their task ids
    sbatch --array=0-<n-1> scripts/counterfactual.sbatch data/<xx>/<cfg> [...]  # one run per array task

Writes <run>/counterfactual/gen-<G>.npz (counts (genotypes, n_dev, n_mut, 128), niches, fitnesses, sigma_dev0,
sigma_mut0) and settings.yaml. Generations already done are skipped (resume, or add generations with a smaller
--every, or other --gens); --gens: only these generations (instead of --every); --grid MIN MAX N: both axes
0 and N - 1 values geometrically spaced from MIN to MAX (instead of --dev / --mut; must hit 1, e.g. 0.01 10 32). Other
settings than those of settings.yaml are refused. --dev-ref S: for runs without developmental noise (s_d0 = 0,
where every factor would give 0), the dev factors multiply S instead: absolute s_d = factor x S (sigma_dev0 of the
npz = S, so `load` gives absolute values; settings.yaml records dev_ref). Runs with s_d0 > 0 are not affected. --task-id T (or $SLURM_ARRAY_TASK_ID): only the
T-th run of --list. Read the results with `noise_counterfactual.load(run_dir)` (entropies, divergences).

Genotypes: the individuals of the samples record at G (distinct niches, at most --size). Cost per generation:
genotypes x n_dev x n_mut x n_evals rollouts (32 x 8 x 8 x 64 = 131k), in fixed batches of --batch
(genotype, s_d, s_m) items (one compilation).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import yaml

from src.config import parse_seeds


def runs_of(folder: Path, seeds: str | None) -> list[Path]:
    from src.experiment import find_runs
    runs = find_runs(folder)
    if seeds is not None:
        keep = set(parse_seeds(seeds))
        runs = [r for r in runs if int(r.name.removeprefix("seed_")) in keep]
    return runs


def check_settings(folder: Path, settings: dict):
    path = folder / "settings.yaml"
    if path.exists():
        old = yaml.safe_load(path.read_text())
        free = ("every", "gens")        # which generations: may change between calls
        if {k: v for k, v in old.items() if k not in free} != {k: v for k, v in settings.items() if k not in free}:
            raise SystemExit(f"{path} has other settings: {old}; delete the folder or use the same settings.")
    folder.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(settings))


def run_one(run_dir: Path, args):
    import jax
    import jax.random as jr
    from src.analysis.noise_counterfactual import FOLDER, make_kernel, original_values
    from src.experiment import load_run, make_algo

    run = load_run(run_dir)
    folder = run_dir / FOLDER
    settings = {"dev_factors": [float(x) for x in args.dev], "mut_factors": [float(x) for x in args.mut],
                "n_evals": args.n_evals, "size": args.size, "every": args.every}
    if args.dev_ref is not None and not original_values(run.config, run.experiment.policy, jax.tree.map(
            lambda x: x[:1], run.load_sample(run.samples[0]).repertoire.genotypes))[0].any():
        settings["dev_ref"] = args.dev_ref
    check_settings(folder, settings)
    if args.gens:
        missing = sorted(set(args.gens) - set(run.samples))
        if missing:
            raise SystemExit(f"{run_dir}: no samples at generations {missing}")
    wanted = sorted(args.gens) if args.gens else [g for g in run.samples if g % args.every == 0]
    gens = [g for g in wanted if not (folder / f"gen-{g}.npz").exists()]
    print(f"{run_dir}: {len(gens)} generations to do", flush=True)
    if not gens:
        return

    _, mutation_fn, _ = make_algo(run.config)
    kernel = make_kernel(run.experiment, mutation_fn, args.n_evals)
    dev_f, mut_f = np.array(settings["dev_factors"]), np.array(settings["mut_factors"])
    n_d, n_m = len(dev_f), len(mut_f)
    for gen in gens:
        start = time.time()
        r = run.load_sample(gen).repertoire
        rows = np.flatnonzero(np.isfinite(r.fitnesses))
        rows = rows[np.unique(r.niche_ids[rows], return_index=True)[1]][:args.size]     # distinct individuals
        genotypes = jax.tree.map(lambda x: x[rows], r.genotypes)
        sd0, sm0 = original_values(run.config, run.experiment.policy, genotypes)
        if args.dev_ref is not None and not sd0.any():
            sd0 = np.full_like(sd0, args.dev_ref)       # no noise of its own: factors of an absolute reference
        # items: (genotype, s_d, s_m), padded to a multiple of the batch size
        g, d, m = (a.ravel() for a in np.meshgrid(np.arange(len(rows)), np.arange(n_d), np.arange(n_m), indexing="ij"))
        n = len(g)
        pad = -n % args.batch
        g, d, m = (np.concatenate([a, np.zeros(pad, int)]) for a in (g, d, m))
        sd, sm = sd0[g] * dev_f[d], sm0 * mut_f[m]
        # same key for all (s_d, s_m) of a genotype: common random numbers
        keys = jax.vmap(lambda i: jr.fold_in(jr.fold_in(jr.key(args.key), gen), i))(r.niche_ids[rows][g])
        counts = []
        for b in range(0, len(g), args.batch):
            s = slice(b, b + args.batch)
            counts.append(np.asarray(kernel(jax.tree.map(lambda x: x[g[s]], genotypes), sd[s].astype(np.float32),
                                            sm[s].astype(np.float32), keys[s], r.descriptors[rows][g[s]])))
        counts = np.concatenate(counts)[:n].reshape(len(rows), n_d, n_m, -1).astype(np.uint16)
        np.savez_compressed(folder / f"gen-{gen}.npz", gen=gen, counts=counts, niches=r.niche_ids[rows],
                            fitnesses=r.fitnesses[rows], descriptors=r.descriptors[rows], sigma_dev0=sd0,
                            sigma_mut0=sm0)
        print(f"  generation {gen}: {len(rows)} genotypes, {time.time() - start:.1f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", default=None)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--dev", type=float, nargs="+", default=[0, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    p.add_argument("--mut", type=float, nargs="+", default=[0, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    p.add_argument("--gens", type=int, nargs="+", default=None)
    p.add_argument("--grid", type=float, nargs=3, default=None, metavar=("MIN", "MAX", "N"))
    p.add_argument("--n-evals", type=int, default=64)
    p.add_argument("--size", type=int, default=32, help="max genotypes per generation")
    p.add_argument("--batch", type=int, default=256, help="(genotype, s_d, s_m) items per call")
    p.add_argument("--key", type=int, default=0)
    p.add_argument("--dev-ref", type=float, default=None,
                   help="runs without developmental noise: dev factors multiply this absolute sigma")
    p.add_argument("--task-id", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID"))
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.grid is not None:
        lo, hi, n = args.grid
        values = [0.0] + [float(f"{v:.6g}") for v in np.geomspace(lo, hi, int(n) - 1)]
        args.dev = args.mut = values
    if 1.0 not in args.dev or 1.0 not in args.mut or 0.0 not in args.mut:
        p.error("--dev must contain 1 and --mut 0 and 1 (originals and developmental distributions).")

    runs = runs_of(args.folder, args.seeds)
    if args.list:
        for i, r in enumerate(runs):
            print(i, r)
        return
    if args.task_id is not None:
        runs = [runs[int(args.task_id)]]
    for r in runs:
        run_one(r, args)


if __name__ == "__main__":
    main()
