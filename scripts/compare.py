"""
compare.py — Compare metrics across multiple run groups.

Loads pre-computed metrics CSVs produced by scripts/analyse.py and produces
time-series and final-step comparison figures.

Usage:
    uv run python -m scripts.compare <group1> <group2> ... [options]

Options:
    --metrics  METRIC [METRIC ...]   metrics to plot (default: all)
    --fig_dir  PATH                  root figures directory (default: figures)
    --out_dir  PATH                  output directory (default: figures/compare_<groups>)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_METRICS = [
    "coverage",
    "qd_score",
    "best_fitness",
    "avg_fitness",
    "avg_genetic_distance",
]


def load_metrics(group: str, fig_dir: Path) -> pd.DataFrame:
    csv_path = fig_dir / group / "metrics.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"No metrics found for group '{group}' at {csv_path}.\n"
            f"Run: uv run python -m scripts.analyse {group}"
        )
    df = pd.read_csv(csv_path)
    df["group"] = group
    return df


def compare_groups(
    group_names: list[str],
    fig_dir: Path = Path("figures"),
    out_dir: Path | None = None,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """
    Compare metrics across run groups.

    Parameters
    ----------
    group_names : run-group names; each must have a figures/<group>/metrics.csv
    fig_dir     : root figures directory produced by analyse.py
    out_dir     : where to save outputs (default: fig_dir/compare_<groups>)
    metrics     : metric columns to compare (default: all numeric columns)

    Returns
    -------
    Combined DataFrame with a 'group' column.
    """
    frames = [load_metrics(g, fig_dir) for g in group_names]
    combined = pd.concat(frames, ignore_index=True)

    numeric_cols = [c for c in combined.columns if c not in ("seed", "step", "group")]
    metrics_to_plot = [m for m in (metrics or DEFAULT_METRICS) if m in numeric_cols]
    if not metrics_to_plot:
        raise ValueError(f"None of the requested metrics found. Available: {numeric_cols}")

    if out_dir is None:
        tag = "_".join(group_names)
        out_dir = fig_dir / f"compare_{tag}"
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
    parser.add_argument("groups", nargs="+", help="Run group names to compare")
    parser.add_argument("--metrics", nargs="+", metavar="METRIC", help="Metrics to compare (default: all)")
    parser.add_argument("--fig_dir", default="figures", help="Root figures directory (default: figures)")
    parser.add_argument("--out_dir", default=None, help="Output directory (default: figures/compare_<groups>)")
    args = parser.parse_args()

    compare_groups(
        group_names=args.groups,
        fig_dir=Path(args.fig_dir),
        out_dir=Path(args.out_dir) if args.out_dir else None,
        metrics=args.metrics,
    )


if __name__ == "__main__":
    main()
