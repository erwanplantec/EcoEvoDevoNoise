"""
compare.py — Compare metrics across experiments / sweep combos.

Reads the metrics.jsonl of the runs and produces time-series and final-generation figures
(mean ± std over seeds), one series per condition (= folder containing the seeds).

Usage:
    uv run python -m scripts.compare <folder> [<folder> ...] [options]

Folders: experiments (data/<xx>/<cfg>; every combo of a sweep is a condition) or single combos.

Options:
    --metrics  METRIC [METRIC ...]   metrics to plot
    --out_dir  PATH                  output directory (default: plots/compare_<names>)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiment import find_runs
from src.log import read_metrics

DEFAULT_METRICS = [
    "coverage",
    "qd_score",
    "best_fitness",
    "avg_fitness",
    "avg_genetic_distance",
]


def load_metrics(folder: Path) -> pd.DataFrame:
    """Metrics of all the runs under `folder`, with `group` (condition) and `seed` columns."""
    frames = []
    for run_dir in find_runs(folder):
        df = pd.DataFrame(read_metrics(run_dir))
        condition = run_dir.resolve().parent
        data = Path("data").resolve()
        df["group"] = str(condition.relative_to(data) if condition.is_relative_to(data) else condition)
        df["seed"] = int(run_dir.name.removeprefix("seed_"))
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No runs under {folder}.")
    return pd.concat(frames, ignore_index=True)


def compare_groups(
    folders: list[Path],
    out_dir: Path | None = None,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Compare the conditions found in `folders`; returns the combined DataFrame."""
    combined = pd.concat([load_metrics(f) for f in folders], ignore_index=True)
    group_names = list(dict.fromkeys(combined["group"]))

    numeric_cols = [c for c in combined.columns if c not in ("seed", "step", "group")]
    metrics_to_plot = [m for m in (metrics or DEFAULT_METRICS) if m in numeric_cols]
    if not metrics_to_plot:
        raise ValueError(f"None of the requested metrics found. Available: {numeric_cols}")

    if out_dir is None:
        out_dir = Path("plots") / ("compare_" + "_".join(f.resolve().name for f in folders))
    out_dir.mkdir(parents=True, exist_ok=True)

    combined.to_csv(out_dir / "metrics.csv", index=False)
    print(f"Combined metrics saved to {out_dir / 'metrics.csv'}")

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    group_color = {g: colors[i % len(colors)] for i, g in enumerate(group_names)}

    _plot_time_series(combined, group_names, metrics_to_plot, group_color, out_dir)
    _plot_final_step(combined, group_names, metrics_to_plot, group_color, out_dir)

    return combined


def _plot_time_series(combined, group_names, metrics, group_color, out_dir):
    ncols = min(len(metrics), 3)
    nrows = (len(metrics) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for ax, metric in zip(axes.flat, metrics):
        for group in group_names:
            agg = (
                combined[combined["group"] == group]
                .dropna(subset=[metric])   # evaluation metrics are not logged at every generation
                .groupby("step")[metric]
                .agg(["mean", "std"])
                .reset_index()
            )
            c = group_color[group]
            ax.plot(agg["step"], agg["mean"], label=group, color=c)
            ax.fill_between(
                agg["step"],
                agg["mean"] - agg["std"],
                agg["mean"] + agg["std"],
                alpha=0.2,
                color=c,
            )
        ax.set_title(metric)
        ax.set_xlabel("step")
        ax.legend(fontsize=7)

    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)

    fig.tight_layout()
    path = out_dir / "comparison_over_time.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Time-series figure saved to {path}")


def _plot_final_step(combined, group_names, metrics, group_color, out_dir):
    final = (
        combined.sort_values("step")
        .groupby(["group", "seed"])
        .last()
        .reset_index()
    )

    ncols = min(len(metrics), 3)
    nrows = (len(metrics) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    x = np.arange(len(group_names))
    for ax, metric in zip(axes.flat, metrics):
        agg = (
            final.groupby("group")[metric]
            .agg(["mean", "std"])
            .reindex(group_names)
        )
        ax.bar(
            x, agg["mean"], yerr=agg["std"], capsize=4,
            color=[group_color[g] for g in group_names],
        )
        ax.set_xticks(x)
        ax.set_xticklabels(group_names, rotation=15, ha="right", fontsize=8)
        ax.set_title(metric)

    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)

    fig.tight_layout()
    path = out_dir / "comparison_final_step.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Final-step figure saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="+", type=Path, help="Experiment or combo folders")
    parser.add_argument("--metrics", nargs="+", metavar="METRIC", help="Metrics to compare (default: all)")
    parser.add_argument("--out_dir", default=None, help="Output directory (default: plots/compare_<names>)")
    args = parser.parse_args()

    compare_groups(
        folders=args.groups,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        metrics=args.metrics,
    )


if __name__ == "__main__":
    main()
