"""Number of species and net speciation rate over time: plots/<exp>/{species_count,speciation_rate}.

    uv run python -m src.analysis.speciation data/baseline data/baseline_short     # first, computes the species
    uv run python -m scripts.figures.species
"""
import numpy as np

from src.analysis.speciation import load_species, smooth, speciation_rate
from src.figures.theme import AQUA, DATA, HALF, INK, MUTED, figure, rgba, save

EXPERIMENTS = {"baseline": 15_000, "baseline_short": 5_000}     # generations
WARMUP = 500        # generation 500 is already open
MIN_CLUSTER_SIZE = 10
SIGMA_COUNT, SIGMA_RATE = 50, 200      # smoothing, generations (of each seed, before averaging)


def panel(exp: str, name: str, label: str, gens: np.ndarray, seeds: np.ndarray, **yaxis):
    """One faint line per seed (rows of `seeds`) and their mean."""
    fig = figure("Generation", label, width=HALF, height=250, showlegend=False,
                 xaxis=dict(range=[0, EXPERIMENTS[exp]], dtick=EXPERIMENTS[exp] // 5 if exp != "baseline" else 5000),
                 yaxis=yaxis)
    fig.add_vrect(x0=0, x1=WARMUP, fillcolor="#f0f0f0", line_width=0, layer="below")
    if exp == "baseline_short":     # too narrow on 15k generations
        fig.add_annotation(text="warmup", x=WARMUP / 2, y=1, yref="paper", yanchor="top", yshift=-4, textangle=-90,
                           showarrow=False, font=dict(size=11, color=MUTED))
    if name == "speciation_rate":
        fig.add_hline(y=0, line=dict(color=INK, width=1), layer="below")
    for y in seeds:
        fig.add_scatter(x=gens, y=y, mode="lines", line=dict(color=rgba(AQUA, 0.25), width=1, simplify=False))
    fig.add_scatter(x=gens, y=seeds.mean(0), mode="lines", line=dict(color=AQUA, width=2.5, simplify=False))
    save(fig, name, f"data/{exp}")


if __name__ == "__main__":
    for exp in EXPERIMENTS:
        runs = [load_species(d, MIN_CLUSTER_SIZE) for d in sorted((DATA / exp).glob("seed_*"))]
        gens = runs[0]["gens"]
        counts = np.stack([r["n_species"] for r in runs])
        panel(exp, "species_count", "Number of species", gens,
              smooth(gens, counts, SIGMA_COUNT, WARMUP - 1), rangemode="tozero")
        panel(exp, "speciation_rate", "Net speciation rate (species / 100 gen.)", gens,
              speciation_rate(gens, counts, SIGMA_RATE, WARMUP - 1))
