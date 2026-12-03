"""Panels of Figure 2 (expansion and diversification), saved separately in plots/baseline_short/ (maps: in seed_<N>/).

    uv run python -m scripts.figures.fig2
"""
import numpy as np
import pandas as pd

from src.experiment import load_run
from src.figures.maps import fitness_map
from src.figures.theme import AQUA, DATA, HALF, INK, MUTED, figure, rgba, save
from src.log import read_metrics
from webui.explorer import task_geometry        # sets JAX to the CPU by default

EXP = "data/baseline_short"
WARMUP = 500        # generations, intervention.warmup of the config
FAILING = 4         # seed that stays at ~40% coverage
SUCCESS = 9
EARLIER = 4000      # generation of the extra map of the failing seed
VMIN = -0.05        # same fitness scale for both maps; lower values (a few outliers) get the same color


def coverage():
    """Coverage over time: one line per seed, mean over all the seeds, failing seed highlighted."""
    runs = {int(p.name.removeprefix("seed_")): pd.DataFrame(read_metrics(p)).set_index("step")["coverage"]
            for p in sorted((DATA / "baseline_short").glob("seed_*"))}
    df = pd.DataFrame(runs).dropna()

    fig = figure("Generation", "Coverage", width=HALF, height=250,
                 xaxis=dict(range=[0, 5000], dtick=1000), yaxis=dict(range=[0, 1], dtick=0.25, tickformat=".0%"),
                 legend=dict(x=1, xanchor="right", y=0.02, yanchor="bottom"))
    fig.add_vrect(x0=0, x1=WARMUP, fillcolor="#f0f0f0", line_width=0, layer="below")
    fig.add_annotation(text="warmup", x=WARMUP / 2, y=1, yref="paper", yanchor="top", yshift=-4, textangle=-90,
                       showarrow=False, font=dict(size=11, color=MUTED))
    for s in df.columns.drop(FAILING):
        fig.add_scatter(x=df.index, y=df[s], mode="lines", line=dict(color=rgba(AQUA, 0.35), width=1),
                        showlegend=False)
    fig.add_scatter(x=df.index, y=df[FAILING], mode="lines", line=dict(color=INK, width=1.2), name="failing seed")
    fig.add_scatter(x=df.index, y=df.mean(axis=1), mode="lines", line=dict(color=AQUA, width=2.5),
                    name=f"mean (n = {df.shape[1]})")
    save(fig, "coverage", EXP)


def maps():
    """Final repertoire of a successful seed and of the failing one, and the failing one at EARLIER."""
    for seed in (SUCCESS, FAILING):
        run = load_run(DATA / "baseline_short" / f"seed_{seed}")
        repertoire = run.load_checkpoint().repertoire
        geometry = task_geometry(run.experiment.task)
        fig = fitness_map(repertoire.fitnesses, repertoire.centroids, geometry, VMIN)
        save(fig, "final_map", f"{EXP}/seed_{seed}")
        if seed == FAILING:     # only the last checkpoint is kept: fitnesses from the population record
            pop = run.population
            i = int(np.flatnonzero(pop["gens"] == EARLIER)[0])
            fitnesses = np.where(pop["occupied"][i], pop["fitnesses"][i].reshape(len(pop["occupied"][i])), -np.inf)
            fig = fitness_map(fitnesses, repertoire.centroids, geometry, VMIN)
            save(fig, f"map_gen-{EARLIER}", f"{EXP}/seed_{seed}")


if __name__ == "__main__":
    coverage()
    maps()
