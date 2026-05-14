"""
continue_experiment.py — Run additional seeds for an existing experiment group.

Loads the config from data/<group_name>/cfg.pkl, detects the highest existing
seed folder, and launches <reps> new seeds starting from the next index.

Usage
-----
uv run python -m scripts.continue_experiment <group_name> [options]
"""

import os
import pickle
import shutil
import zipfile
from functools import partial
from pathlib import Path

import jax
import jax.random as jr
import matplotlib.pyplot as plt

from scripts.run_experiment import (
    get_kwargs,
    make_algo,
    make_crossover_fn,
    make_intervention_fn,
    make_pairing_fn,
    make_policy,
    make_task,
)
from src.ckpt import ckpt_fn
from src.qd import METRICS, make_evaluation_fn
from src.qd.train import make_train_fn

DATA_DIR = Path("data")


def _resolve_group(group_name: str) -> Path:
    folder = DATA_DIR / group_name
    zip_path = DATA_DIR / f"{group_name}.zip"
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
        f"No group '{group_name}' found in {DATA_DIR}/ (checked folder and .zip)"
    )


def _next_seed_idx(group_folder: Path) -> int:
    """Return 1 + the highest numeric seed folder index (0 if none exist)."""
    existing = [int(d.name) for d in group_folder.iterdir() if d.is_dir() and d.name.isdigit()]
    return max(existing) + 1 if existing else 0


def continue_run(
    cfg: dict,
    group_data_folder: str,
    start_seed_idx: int,
    random_seed: int = 42,
    nb_seeds: int = 1,
    log: bool = False,
    project: str = "ednn",
    eval_freq: int = 1,
    full_ckpt_freq: int = 500,
    keep_ckpts: bool = False,
    sampling_freq: int = -1,
    sampling_size: int = 16,
    log_sample: bool = False,
):
    repertoire_cls, mutation_fn, centroids = make_algo(cfg)
    crossover_fn  = make_crossover_fn(cfg)
    pairing_fn    = make_pairing_fn(cfg)
    policy, policy_fctry = make_policy(
        cfg, has_evolvable_mutation_rate=cfg["mutation"]["which"] == "evolvable"
    )
    task          = make_task(cfg, policy)
    metrics_fn    = METRICS[cfg["repertoire"]["which"]]
    intervention_fn = make_intervention_fn(cfg)
    evaluation_fn = make_evaluation_fn(cfg, task, mutation_fn, intervention_fn)

    logger = None
    group_id = Path(group_data_folder).name
    if log:
        from src.log import WandbLogger
        logger = WandbLogger(evaluation_fn, project, evaluation_frequency=eval_freq)

    KEY  = jr.key(random_seed)
    keys = jr.split(KEY, nb_seeds)

    do_sampling  = sampling_freq > 0
    do_full_ckpt = True
    ckpting      = do_full_ckpt or do_sampling

    for i in range(nb_seeds):
        seed_idx = start_seed_idx + i
        print(f"Running seed index {seed_idx} …")

        full_ckpt_folder   = f"{group_data_folder}/{seed_idx}/ckpts"
        samples_ckpt_folder = f"{group_data_folder}/{seed_idx}/samples"
        os.makedirs(full_ckpt_folder,    exist_ok=True)
        os.makedirs(samples_ckpt_folder, exist_ok=True)

        full_ckpt_fn_i = partial(
            ckpt_fn,
            folder=full_ckpt_folder,
            frequency=full_ckpt_freq,
            keep_previous=keep_ckpts,
            steps=cfg["train_steps"],
            log_sample=False,
        )
        if do_sampling:
            sample_fn = partial(
                ckpt_fn,
                folder=samples_ckpt_folder,
                frequency=sampling_freq,
                steps=cfg["train_steps"],
                clbk_fn=lambda state: state.replace(
                    repertoire=state.repertoire.select(state.key, sampling_size)
                ),
                log_sample=log_sample,
                keep_previous=True,
            )

        def _ckpt_fn(state):
            full_ckpt_fn_i(state)
            if do_sampling:
                sample_fn(state)

        train_fn = make_train_fn(
            repertoire_cls,
            mutation_fn,
            task,
            policy_fctry,
            centroids=centroids,
            N=cfg["N"],
            K=cfg["K"],
            nb_init_genotypes=cfg.get("nb_init_genotypes", cfg["N"]),
            crossover_fn=crossover_fn,
            pairing_fn=pairing_fn,
            metrics_fn=metrics_fn,
            intervention_fn=intervention_fn,
            logger=logger,
            train_steps=cfg["train_steps"],
            return_trace=False,
            repertoire_kwargs=get_kwargs(cfg["repertoire"]),
            ckpt_fn=_ckpt_fn if ckpting else None,
        )

        if log:
            logger.init(cfg, group=group_id)

        final_state, _ = jax.block_until_ready(train_fn(keys[i]))

        if log:
            import wandb
            from src.plot import plot_repertoire
            fig, ax = plt.subplots()
            plot_repertoire(final_state.repertoire, ax=ax)
            wandb.log({"repertoire_fitness": wandb.Image(fig)})
            if hasattr(final_state.repertoire, "spe_scores"):
                fig, ax = plt.subplots()
                plot_repertoire(final_state.repertoire, ax=ax, color_attr="spe_scores")
                wandb.log({"repertoire_spe": wandb.Image(fig)})
            logger.finish()
            try:
                os.system("uv run python -m wandb sync --clean-force --clean-old-hours 0")
            except Exception:
                pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Continue an existing experiment group with new seeds."
    )
    parser.add_argument("group_name",       help="Name of the experiment group (folder or zip in data/)")
    parser.add_argument("-r", "--reps",     type=int,  default=1,     help="Number of new seeds to run")
    parser.add_argument("-s", "--seed",     type=int,  default=42,    help="Base random seed for new runs")
    parser.add_argument("-l", "--log",      type=int,  default=1,     help="Enable W&B logging (1/0)")
    parser.add_argument("-p", "--project",  type=str,  default="ednn")
    parser.add_argument("-fcf", "--full_ckpt_frequency", type=int, default=500)
    parser.add_argument("-kac", "--keep_ckpts",  action="store_true")
    parser.add_argument("-sf",  "--sample_frequency", type=int, default=-1)
    parser.add_argument("-ss",  "--sample_size",      type=int, default=16)
    parser.add_argument("-ls",  "--log_sample",       action="store_true")
    parser.add_argument("-ef",  "--eval_frequency",   type=int, default=1)
    args = parser.parse_args()

    group_folder = _resolve_group(args.group_name)

    cfg_path = group_folder / "cfg.pkl"
    if not cfg_path.exists():
        raise FileNotFoundError(f"No cfg.pkl found in {group_folder}")
    with open(cfg_path, "rb") as f:
        cfg = pickle.load(f)
    print(f"Loaded config from {cfg_path}")

    start_idx = _next_seed_idx(group_folder)
    existing_count = start_idx
    print(f"Found {existing_count} existing seed(s). New seeds will start at index {start_idx}.")

    continue_run(
        cfg=cfg,
        group_data_folder=str(group_folder),
        start_seed_idx=start_idx,
        random_seed=args.seed,
        nb_seeds=args.reps,
        log=bool(args.log),
        project=args.project,
        eval_freq=args.eval_frequency,
        full_ckpt_freq=args.full_ckpt_frequency,
        keep_ckpts=args.keep_ckpts,
        sampling_freq=args.sample_frequency,
        sampling_size=args.sample_size,
        log_sample=args.log_sample,
    )

    shutil.make_archive(str(group_folder), "zip", "data", args.group_name)
    shutil.rmtree(group_folder)
    print(f"Re-zipped {group_folder} and removed unzipped folder.")
