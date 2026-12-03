import pickle
import zipfile
from pathlib import Path
import jax, jax.numpy as jnp, jax.random as jr
import numpy as np
from scipy import stats

import yaml

from src.experiment import find_runs, load_run

from .utils import to_numpy, compute_distribution

from .species import make_species_analysis
from .counterfactual import build_cf_components, counterfactual_analysis
from .genetic import genetic_analysis

import matplotlib.pyplot as plt
import matplotlib as mpl
plt.style.use("fivethirtyeight")
mpl.rcParams["axes.facecolor"] = "#ffffff"
#mpl.rcParams["axes.edgecolor"] = "#ffffff"
mpl.rcParams["figure.facecolor"] = "#ffffff"
mpl.rcParams["savefig.dpi"] = 300
prop_cycle = mpl.rcParams['axes.prop_cycle']
cycle_colors = prop_cycle.by_key()['color']


DATA_DIR = Path("data")


def _resolve_run(run_name: str) -> Path:
    """
    Return the path to the folder of seeds: an experiment / combo folder (data/<xx>/<cfg>[/<combo>],
    with or without the leading data/), or an old W&B group id. For old groups, if only a zip exists, unzip it in-place and delete the zip.
    Raises FileNotFoundError if neither is found.
    """
    folder = Path(run_name) if Path(run_name).exists() else DATA_DIR / run_name
    zip_path = DATA_DIR / f"{run_name}.zip"

    if folder.exists():
        return folder

    if zip_path.exists():
        print(f"Unzipping {zip_path} …")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(DATA_DIR)
        zip_path.unlink()
        print(f"Removed {zip_path}")
        return folder

    raise FileNotFoundError(
        f"No run named '{run_name}' found in {DATA_DIR}/ (checked folder and .zip)"
    )


def _load_cfg(run_folder: Path, run_name: str) -> dict:
    """
    Load the experiment config: config.yaml of the first seed, or cfg.pkl for old W&B groups.
    If both are missing, recover it from wandb by finding a run whose group == run_name.
    The recovered config is saved as cfg.yml for future use.
    """
    new_runs = sorted(run_folder.glob("seed_*/config.yaml"))
    if new_runs:
        return load_run(new_runs[0].parent).config

    cfg_path = run_folder / "cfg.pkl"

    if cfg_path.exists():
        with open(cfg_path, "rb") as f:
            return pickle.load(f)

    print(f"no config found — querying wandb for group '{run_name}' …")
    import wandb
    api = wandb.Api()
    runs = list(api.runs("erpl/ednn", filters={"group": run_name}, lazy=False))
    if not runs:
        raise RuntimeError(f" wandb runs found with group='{run_name}'")

    cfg = dict(runs[0].config)
    try:
        cfg["mutation"]["mut_rate"] = float(cfg["mutation"]["mut_rate"])
    except:
        pass
    with open(cfg_path, "wb") as f:
        pickle.dump(cfg, f)
    print(f"Config recovered from wandb and saved to {cfg_path}")
    return cfg


def _build_components(cfg: dict, k_evals: int=128):
    """Reinstantiate all experiment components from a config dict."""
    from src.experiment import (
        make_algo, make_policy, make_task,
        make_crossover_fn, make_pairing_fn, make_intervention_fn,
    )
    from src.qd import METRICS

    repertoire_cls, mutation_fn, centroids = make_algo(cfg)
    crossover_fn  = make_crossover_fn(cfg)
    pairing_fn    = make_pairing_fn(cfg)
    policy, policy_fctry = make_policy(
        cfg, has_evolvable_mutation_rate=cfg["mutation"]["which"] == "evolvable"
    )
    task          = make_task(cfg, policy)
    metrics_fn    = METRICS[cfg["repertoire"]["which"]]
    intervention_fn = make_intervention_fn(cfg, task)

    from src.qd.mapelites import GenotypeInfos as _GenotypeInfos
    eval_fn = jax.jit(lambda g, k: task.eval(g, k, None))
    _dummy_gi = _GenotypeInfos(
        generation=jnp.array(cfg.get("train_steps", 0), dtype=jnp.uint32),
        age=jnp.zeros((), dtype=jnp.uint32),
    )
    def mut_eval_fn(g, k):
        km, ke = jr.split(k)
        return eval_fn(mutation_fn(g, km, _dummy_gi), ke)

    # k_eval(genotypes, key): for each genotype, sample n evaluations
    k_eval = jax.jit(lambda g, k: jax.vmap(eval_fn, in_axes=(None,0))(g, jr.split(k, k_evals)))
    k_mut_eval = jax.jit(lambda g, k: jax.vmap(mut_eval_fn, in_axes=(None,0))(g, jr.split(k, k_evals)))

    batched_k_eval = jax.jit(jax.vmap(k_eval, in_axes=(0,None)))
    batched_k_mut_eval = jax.jit(jax.vmap(k_mut_eval, in_axes=(0,None)))

    return dict(
        cfg             = cfg,
        repertoire_cls  = repertoire_cls,
        mutation_fn     = mutation_fn,
        crossover_fn    = crossover_fn,
        pairing_fn      = pairing_fn,
        policy          = policy,
        policy_fctry    = policy_fctry,
        task            = task,
        metrics_fn      = metrics_fn,
        intervention_fn = intervention_fn,
        centroids       = centroids,
        k_eval          = k_eval,
        k_mut_eval      = k_mut_eval,
        batched_k_mut_eval = batched_k_mut_eval,
        batched_k_eval  = batched_k_eval,
        mut_eval_fn = mut_eval_fn,
    )

def analyse_sample(repertoire, components, do_cf_analysis, do_species_analysis,
                   existing: dict | None = None):
    metrics = existing if existing is not None else {}

    occupied = ~np.isinf(repertoire.fitnesses)
    if not np.any(occupied):
        print("  Repertoire is empty, skipping.")
        return metrics
    genotypes = jax.tree.map(lambda x: x[occupied], repertoire.genotypes)

    # reuse pre-computed samples and distributions if already present
    have_samples = "ms" in metrics and "ds" in metrics
    if have_samples:
        print("  Reusing cached samples and distributions.")
        all_m = metrics["ms"]
        all_d = metrics["ds"]
    else:
        _, all_m_samples, _ = to_numpy(components["batched_k_mut_eval"](genotypes, jr.key(0)))
        _, all_d_samples, _ = to_numpy(components["batched_k_eval"](genotypes, jr.key(0)))

        all_m = np.stack([compute_distribution(m, repertoire.centroids) for m in all_m_samples])
        all_d = np.stack([compute_distribution(d, repertoire.centroids) for d in all_d_samples])

        m_entropies = stats.entropy(all_m, axis=-1)
        d_entropies = stats.entropy(all_d, axis=-1)

        metrics["m_samples"] = all_m_samples
        metrics["d_samples"] = all_d_samples
        metrics["ms"] = all_m
        metrics["ds"] = all_d
        metrics["H(m)"] = m_entropies
        metrics["H(d)"] = d_entropies
        metrics["avg(H(m))"] = np.mean(m_entropies)
        metrics["avg(H(d))"] = np.mean(d_entropies)

    if do_species_analysis:
        metrics["species"] = make_species_analysis(genotypes, all_m, all_d, repertoire.centroids)

    if do_cf_analysis:
        metrics["counterfactual"] = counterfactual_analysis(genotypes, components)

    return metrics


def _step(p: Path) -> int:
    stem = p.stem
    return int(stem.split("-")[1]) if "-" in stem else 0


def _open_seed(seed_folder: Path):
    """
    Return (load_last, sample_steps, load_sample) for a seed folder: a new run (.eqx files) or a
    seed of an old W&B group (pickles). load_last is None if there is no checkpoint.
    """
    if (seed_folder / "config.yaml").exists():
        run = load_run(seed_folder)
        return (run.load_checkpoint if run.checkpoints else None), run.samples, run.load_sample

    def _load(path: Path):
        with open(path, "rb") as f:
            return pickle.load(f)

    ckpts = list((seed_folder / "ckpts").glob("*.pkl"))
    samples = {_step(p): p for p in (seed_folder / "samples").glob("*.pkl")}
    load_last = (lambda: _load(max(ckpts, key=_step))) if ckpts else None
    return load_last, sorted(samples), lambda step: _load(samples[step])


def analyse_seed(seed: int, seed_folder: Path, plots_dir: Path, cfg: dict, components: dict,
                 do_cf_analysis: bool, do_species_analysis: bool, do_samples_analysis: bool,
                 do_genetic_analysis: bool = False):
    """Run all analyses for a single seed. Add per-seed figures and metrics here."""
    print(f"  Analysing seed {seed} …")

    metrics_path = seed_folder / "metrics.pkl"
    if metrics_path.exists():
        with open(metrics_path, "rb") as f:
            metrics = pickle.load(f)
        print(f"  Loaded existing metrics from {metrics_path}")
    else:
        metrics = dict()

    load_last, sample_steps, load_sample = _open_seed(seed_folder)
    if load_last is None:
        print(f"  No checkpoints found in {seed_folder}, skipping.")
        return
    repertoire = load_last().repertoire

    metrics["last_ckpt"] = analyse_sample(repertoire, components, do_cf_analysis, do_species_analysis,
                                           existing=metrics.get("last_ckpt"))

    if do_samples_analysis or do_genetic_analysis:
        if not sample_steps:
            print(f"  No sample files found in {seed_folder}, skipping.")
        else:
            if "samples" not in metrics:
                metrics["samples"] = {}
            samples_genotypes = {}
            for step in sample_steps:
                sample_ckpt = load_sample(step)
                s_rep = sample_ckpt.repertoire
                s_occupied = ~np.isinf(s_rep.fitnesses)
                if do_samples_analysis:
                    print(f"  Analysing sample step={step} …")
                    metrics["samples"][step] = analyse_sample(s_rep, components, do_cf_analysis, do_species_analysis,
                                                              existing=metrics["samples"].get(step))
                if do_genetic_analysis and np.any(s_occupied):
                    samples_genotypes[step] = jax.tree.map(lambda x: x[s_occupied], s_rep.genotypes)

            if do_genetic_analysis and samples_genotypes:
                print("  Running genetic analysis across samples …")
                metrics["genetic"] = genetic_analysis(samples_genotypes, seed_folder)

    with open(metrics_path, "wb") as f:
        pickle.dump(metrics, f)
    print(f"  Metrics saved to {metrics_path}")


def _seed_index(folder: Path) -> int:
    return int(folder.name.removeprefix("seed_"))


def main(run_name: str,
         do_cf_analysis: bool,
         do_species_analysis: bool,
         do_samples_analysis: bool = False,
         do_genetic_analysis: bool = False,
         seeds: list[int] | None = None):
    run_folder = _resolve_run(run_name)
    if (run_folder / "sweep.yaml").exists():   # sweep: one analysis per combo
        for combo in sorted({p.parent for p in find_runs(run_folder)}):
            main(str(combo), do_cf_analysis, do_species_analysis, do_samples_analysis, do_genetic_analysis, seeds)
        return
    print(f"Analysing run: {run_folder}")

    plots_dir = run_folder / "plots"
    plots_dir.mkdir(exist_ok=True)
    print(f"Plots directory: {plots_dir}")

    cfg = _load_cfg(run_folder, run_name)
    print(f"Config loaded: {list(cfg.keys())}")

    components = _build_components(cfg)
    print("Components built:", list(components.keys()))

    if do_cf_analysis:
        print("Building counterfactual eval functions …")
        build_cf_components(components, min_val=1e-3)
        print("Counterfactual components ready.")

    seed_folders = sorted(
        [d for d in run_folder.iterdir() if d.is_dir() and d.name.removeprefix("seed_").isdigit()],
        key=_seed_index
    )
    if seeds is not None:
        seed_folders = [d for d in seed_folders if _seed_index(d) in seeds]
    print(f"Analysing {len(seed_folders)} seed(s): {[_seed_index(d) for d in seed_folders]}")

    for seed_folder in seed_folders:
        seed = _seed_index(seed_folder)
        analyse_seed(seed, seed_folder, plots_dir, cfg, components,
                     do_cf_analysis=do_cf_analysis, do_species_analysis=do_species_analysis,
                     do_samples_analysis=do_samples_analysis, do_genetic_analysis=do_genetic_analysis)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name", help="experiment or combo folder (e.g. data/<xx>/<cfg>), or old W&B group id")
    parser.add_argument("--cf",      action="store_true", help="Run counterfactual analysis")
    parser.add_argument("--species", action="store_true", help="Run species analysis")
    parser.add_argument("--samples", action="store_true", help="Run analysis on samples")
    parser.add_argument("--genetic", action="store_true", help="Run genetic PCA analysis across samples")
    parser.add_argument("--seeds", nargs="+", type=int, metavar="SEED",
                        help="Seed indices to analyse (default: all seeds)")
    args = parser.parse_args()
    main(args.run_name, do_cf_analysis=args.cf, do_species_analysis=args.species,
         do_samples_analysis=args.samples, do_genetic_analysis=args.genetic,
         seeds=args.seeds)
