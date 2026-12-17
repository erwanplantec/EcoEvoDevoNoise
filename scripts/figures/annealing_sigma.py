"""Mutation size σ_mut as a function of the lineage generation, for every decay rate: plots/annealing/annealing_sigma.

    uv run python -m scripts.figures.annealing_sigma

Theoretical curve of the `annealed` mutation of configs/annealing.yml (src/qd/mutation.py, linear, no warmup):
σ = clip(σ_0 - decay × g, σ_min, σ_0), g = generation of the lineage (depth). No data.
"""
import numpy as np

from scripts.figures.annealing_curves import DECAYS, EXP, LABELS, VIVID
from src.config import load_config
from src.figures.theme import HALF, MUTED, figure, legend_on_top, ordered_colors, save

CONFIG = "configs/annealing.yml"


def main():
    m = load_config(CONFIG)["mutation"]
    assert m["which"] == "annealed" and m["decay_mode"] == "linear" and m["warmup"] == 0, m
    g = np.logspace(1, 5, 2000)
    fig = figure("Lineage generation", "σ<sub>mut</sub>", width=round(1.3 * HALF), height=300,
                 xaxis=dict(type="log", range=[1, 5], tickvals=[10, 100, 1000, 10_000, 100_000],
                            ticktext=["10", "100", "1k", "10k", "100k"]),
                 yaxis=dict(range=[0, 0.032], dtick=0.01),
                 legend=dict(title_text="Decay", itemwidth=30, entrywidth=52, font_size=11))
    for decay, label, color in zip(DECAYS, ["0"] + LABELS[1:], [MUTED] + ordered_colors(len(DECAYS) - 1, VIVID)):
        sigma = np.clip(m["sigma_zero"] - float(decay) * g, m["sigma_min"], m["sigma_zero"])
        fig.add_scatter(x=g, y=sigma, mode="lines", name=label, line_color=color)
    save(legend_on_top(fig), "annealing_sigma", f"data/{EXP}")


if __name__ == "__main__":
    main()
