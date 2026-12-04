"""Number of species and net speciation rate over time: plots/<exp>/{species_count,speciation_rate}.

The two panels are to be stacked, count above rate: shared x axis (labels on the rate only), same plot area, 250 px
tall together like the other panels.

    uv run python -m src.analysis.speciation data/baseline data/baseline_short     # first, computes the species
    uv run python -m scripts.figures.species
"""
import numpy as np

from src.analysis.speciation import load_species, smooth, speciation_rate
from src.figures.theme import AQUA, DATA, INK, MUTED, figure, rgba, save

EXPERIMENTS = {"baseline": 15_000, "baseline_short": 5_000}     # generations
LOG_X = {"baseline"}
WARMUP = 500        # generation 500 is already open
MIN_CLUSTER_SIZE = 10
WIDTH = 240                                # px
PLOT, TOP, LEFT = 76, 24, 40               # px: height of the plot area, margins
BOTTOM = {"species_count": 8, "speciation_rate": 42}
SIGMA_COUNT, SIGMA_RATE = 50, 200      # smoothing, generations (of each seed, before averaging)


def panel(exp: str, name: str, label: str, gens: np.ndarray, seeds: np.ndarray, **yaxis):
    """One faint line per seed (rows of `seeds`) and their mean."""
    if exp in LOG_X:        # from the opening: a single species before
        seeds, gens = seeds[:, gens >= WARMUP], gens[gens >= WARMUP]
        xaxis = dict(type="log", range=np.log10([WARMUP, EXPERIMENTS[exp]]), tickvals=[500, 1000, 2000, 5000, 10_000],
                     ticktext=["500", "1k", "2k", "5k", "10k"])
    else:
        xaxis = dict(range=[0, EXPERIMENTS[exp]], tickvals=list(range(0, EXPERIMENTS[exp] + 1, 1000)),
                     ticktext=["0"] + [f"{k}k" for k in range(1, EXPERIMENTS[exp] // 1000 + 1)])
    bottom = BOTTOM[name]
    fig = figure("Generation" if name == "speciation_rate" else None, label, width=WIDTH, height=TOP + PLOT + bottom,
                 showlegend=False, margin=dict(l=LEFT, r=20, t=TOP, b=bottom), xaxis=xaxis, yaxis=yaxis)
    fig.update_annotations(yshift=3)        # y label closer to the plot
    fig.update_xaxes(automargin=False, showticklabels=name == "speciation_rate", title_standoff=4)
    fig.update_yaxes(automargin=False)
    if exp not in LOG_X:
        fig.add_vrect(x0=0, x1=WARMUP, fillcolor="#f0f0f0", line_width=0, layer="below")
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
              smooth(gens, counts, SIGMA_COUNT, WARMUP - 1), rangemode="tozero", dtick=10)
        kept = gens <= gens[-1] - 2 * SIGMA_RATE        # the end is distorted by the edge of the smoothing
        panel(exp, "speciation_rate", "Net speciation rate (/100 gen.)", gens[kept],
              speciation_rate(gens, counts, SIGMA_RATE, WARMUP - 1)[:, kept], dtick=1)
        print(exp, "rate shown up to generation", gens[kept][-1])
