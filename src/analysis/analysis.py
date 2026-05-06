import pickle
import zipfile
from pathlib import Path

import yaml


DATA_DIR = Path("data")


def _resolve_run(run_name: str) -> Path:
    """
    Return the path to the unzipped run folder.
    If only a zip exists, unzip it in-place and delete the zip.
    Raises FileNotFoundError if neither is found.
    """
    folder = DATA_DIR / run_name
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
    Load the experiment config from cfg.yml in the run folder.
    If missing, recover it from wandb by finding a run whose group == run_name.
    The recovered config is saved as cfg.yml for future use.
    """
    cfg_path = run_folder / "cfg.yml"

    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f)

    print(f"cfg.yml not found — querying wandb for group '{run_name}' …")
    import wandb
    api = wandb.Api()
    runs = list(api.runs("erpl/ednn/", filters={"group": run_name}))
    if not runs:
        raise RuntimeError(f"No wandb runs found with group='{run_name}'")

    cfg = dict(runs[0].config)
    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)
    print(f"Config recovered from wandb and saved to {cfg_path}")
    return cfg


def _build_components(cfg: dict):
    """Reinstantiate all experiment components from a config dict."""
    from scripts.run_experiment import (
        make_algo, make_policy, make_task,
        make_crossover_fn, make_pairing_fn, make_intervention_fn,
    )
    from src.qd import METRICS, make_evaluation_fn

    repertoire_cls, mutation_fn, centroids = make_algo(cfg)
    crossover_fn  = make_crossover_fn(cfg)
    pairing_fn    = make_pairing_fn(cfg)
    policy, policy_fctry = make_policy(
        cfg, has_evolvable_mutation_rate=cfg["mutation"]["which"] == "evolvable"
    )
    task          = make_task(cfg, policy)
    metrics_fn    = METRICS[cfg["repertoire"]["which"]]
    intervention_fn = make_intervention_fn(cfg)
    evaluation_fn = make_evaluation_fn(cfg, task, mutation_fn, intervention_fn) #type:ignore

    return dict(
        repertoire_cls  = repertoire_cls,
        mutation_fn     = mutation_fn,
        crossover_fn    = crossover_fn,
        pairing_fn      = pairing_fn,
        policy          = policy,
        policy_fctry    = policy_fctry,
        task            = task,
        metrics_fn      = metrics_fn,
        intervention_fn = intervention_fn,
        evaluation_fn   = evaluation_fn,
        centroids       = centroids,
    )


def analyse_seed(seed: int, seed_folder: Path, plots_dir: Path, cfg: dict, components: dict):
    """Run all analyses for a single seed. Add per-seed figures and metrics here."""
    print(f"  Analysing seed {seed} …")

    metrics = dict()


def main(run_name: str):
    run_folder = _resolve_run(run_name)
    print(f"Analysing run: {run_folder}")

    plots_dir = run_folder / "plots"
    plots_dir.mkdir(exist_ok=True)
    print(f"Plots directory: {plots_dir}")

    cfg = _load_cfg(run_folder, run_name)
    print(f"Config loaded: {list(cfg.keys())}")

    components = _build_components(cfg)
    print("Components built:", list(components.keys()))

    seed_folders = sorted(
        [d for d in run_folder.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name)
    )
    print(f"Found {len(seed_folders)} seed(s): {[int(d.name) for d in seed_folders]}")

    for seed_folder in seed_folders:
        seed = int(seed_folder.name)
        analyse_seed(seed, seed_folder, plots_dir, cfg, components)



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name")
    args = parser.parse_args()
    main(args.run_name)
