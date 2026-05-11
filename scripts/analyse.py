"""
analyse.py  —  compute metrics and figures for a finished experimental run.

Usage:
    uv run python -m scripts.analyse <run_name> [options]

<run_name> is the folder or zip name inside data/ (without .zip extension).

The script:
  - loads all seeds and all checkpoints found in the run
  - computes per-checkpoint metrics (coverage, qd_score, avg_fitness, avg_genetic_distance, …)
  - saves a CSV of metrics to figures/<run_name>/metrics.csv
  - saves figures to figures/<run_name>/
"""

import argparse
import io
import os
import pickle
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.qd.train import TrainState
from src.qd.mapelites import MapElitesRepertoire
from src.plot import plot_repertoire


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _load_pkl(data: bytes) -> TrainState:
    return pickle.loads(data)


def iter_checkpoints(
    run_path: Path,
    seeds: list[int] | None = None,
) -> list[tuple[int, int, TrainState]]:
    """
    Return (seed, step, state) for every checkpoint found in a run.
    Handles both unzipped folders and zip archives.

    Parameters
    ----------
    run_path : path to the run folder or zip (without .zip suffix)
    seeds    : if given, only load checkpoints for these seed indices;
               by default all seeds are loaded
    """
    records = []

    zip_path = run_path.with_suffix(".zip")
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            pkl_names = [n for n in zf.namelist() if n.endswith(".pkl")]
            for name in sorted(pkl_names):
                parts = Path(name).parts  # run/seed/ckpts/gen-X.pkl or data.pkl
                if len(parts) < 4:
                    continue
                seed = int(parts[1])
                if seeds is not None and seed not in seeds:
                    continue
                stem = Path(parts[-1]).stem
                step = int(stem.split("-")[1]) if "-" in stem else 0
                with zf.open(name) as f:
                    state = _load_pkl(f.read())
                records.append((seed, step, state))
    elif run_path.exists():
        for seed_dir in sorted(run_path.iterdir()):
            if not seed_dir.is_dir():
                continue
            try:
                seed = int(seed_dir.name)
            except ValueError:
                continue
            if seeds is not None and seed not in seeds:
                continue
            for ckpt_dir in [seed_dir / "ckpts", seed_dir / "samples"]:
                if not ckpt_dir.exists():
                    continue
                for pkl_file in sorted(ckpt_dir.glob("*.pkl")):
                    stem = pkl_file.stem
                    step = int(stem.split("-")[1]) if "-" in stem else 0
                    with open(pkl_file, "rb") as f:
                        state = _load_pkl(f.read())
                    records.append((seed, step, state))
    else:
        raise FileNotFoundError(f"No run found at {run_path} or {zip_path}")

    return records


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(state: TrainState) -> dict:
    rep = state.repertoire
    occupied = ~jnp.isinf(rep.fitnesses)
    nb_occupied = int(occupied.sum())
    n_centroids = rep.fitnesses.shape[0]

    coverage   = nb_occupied / n_centroids
    qd_score   = float(jnp.sum(jnp.where(occupied, rep.fitnesses, 0.0)))
    best_fit   = float(jnp.max(rep.fitnesses))
    avg_fit    = qd_score / nb_occupied if nb_occupied > 0 else 0.0

    # average pairwise genetic distance
    from jax.flatten_util import ravel_pytree
    flat = jax.vmap(lambda g: ravel_pytree(g)[0])(rep.genotypes)
    flat = jnp.where(occupied[:, None], flat, 0.0)
    dists = jnp.sqrt(jnp.sum((flat[:, None] - flat[None]) ** 2, axis=-1))
    pair_mask = occupied[:, None] & occupied[None]
    nb_pairs = nb_occupied * (nb_occupied - 1)
    avg_gdist = float(jnp.sum(jnp.where(pair_mask, dists, 0.0)) / nb_pairs) if nb_pairs > 0 else 0.0

    return {
        "coverage":             coverage,
        "qd_score":             qd_score,
        "best_fitness":         best_fit,
        "avg_fitness":          avg_fit,
        "nb_occupied":          nb_occupied,
        "avg_genetic_distance": avg_gdist,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_repertoire(state: TrainState, out_path: Path):
    fig, ax = plt.subplots(figsize=(5, 5))
    plot_repertoire(state.repertoire, ax=ax)
    ax.set_title(f"Repertoire — step {state.steps}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def fig_metrics_over_time(df: pd.DataFrame, out_dir: Path):
    metrics_to_plot = ["coverage", "qd_score", "avg_fitness", "avg_genetic_distance"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.flat, metrics_to_plot):
        if col not in df.columns:
            continue
        for seed, grp in df.groupby("seed"):
            ax.plot(grp["step"], grp[col], label=f"seed {seed}", alpha=0.8)
        ax.set_xlabel("step")
        ax.set_title(col)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_over_time.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name", help="Name of the run inside data/ (without .zip)")
    parser.add_argument("--data_dir", default="data", help="Root data directory")
    parser.add_argument("--out_dir", default="figures", help="Root output directory")
    parser.add_argument(
        "--seeds", nargs="+", type=int, metavar="SEED",
        help="Seed indices to analyse (default: all seeds)"
    )
    args = parser.parse_args()

    run_path = Path(args.data_dir) / args.run_name
    out_dir  = Path(args.out_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoints from {run_path} …")
    records = iter_checkpoints(run_path, seeds=args.seeds)
    if not records:
        raise RuntimeError("No checkpoints found.")
    print(f"  {len(records)} checkpoint(s) found.")

    rows = []
    for seed, step, state in records:
        print(f"  seed={seed}  step={step}  computing metrics …")
        m = compute_metrics(state)
        rows.append({"seed": seed, "step": step, **m})

        # save a repertoire figure for the final step of each seed
        last_step = max(s for se, s, _ in records if se == seed)
        if step == last_step:
            fig_repertoire(state, out_dir / f"repertoire_seed{seed}.png")

    df = pd.DataFrame(rows).sort_values(["seed", "step"]).reset_index(drop=True)
    csv_path = out_dir / "metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"Metrics saved to {csv_path}")

    if df["step"].nunique() > 1:
        fig_metrics_over_time(df, out_dir)
        print(f"Time-series figure saved to {out_dir}/metrics_over_time.png")

    print("Done.")


if __name__ == "__main__":
    main()
