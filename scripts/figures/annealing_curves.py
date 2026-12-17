"""Coverage, developmental / mutational entropy and genetic diversity over time, for every decay rate of the
mutation size: plots/annealing/annealing_curves.

    uv run python -m scripts.figures.annealing_curves

From the training logs of data/annealing/decay=<D>_sigma=<SIGMA>/seed_*: coverage and genetic diversity (`avg_genetic_distance`,
mean pairwise distance between the genotypes of the repertoire) every 10 generations, H(d) and H(m) every 50
(32 genotypes, 64 developments / mutations each; converted to bits). Kept every EVERY generations. Line: mean over the
seeds, band: std; smoothed in log time like entropies.py. Decay 0 (constant σ) in grey.
"""
import numpy as np
from plotly.subplots import make_subplots

from scripts.figures.entropies import LOG_X, START
from scripts.figures.species_interactions import smooth_log
from src.experiment import load_run
from src.figures.theme import DATA, INK, MUTED, WIDTH, add_band, ordered_colors, save

EXP = "annealing"
WARMUP = 500
EVERY = 50
SIGMA = "0.05"          # developmental noise of the runs shown
DECAYS = ["0.0", "1e-06", "5e-06", "1e-05", "5e-05", "0.0001"]
LABELS = ["0 (constant)", "1e-6", "5e-6", "1e-5", "5e-5", "1e-4"]
# decay colors: the ORDERED scale of the theme (teal -> dark blue), more saturated
VIVID = [[i / 4, c] for i, c in enumerate(["#00c4a0", "#0099f0", "#1f5cf0", "#4a24d6", "#2a0a85"])]
ROWS = {        # column -> (title, scale, y axis)
    "coverage": ("Coverage", 1, dict(range=[0, 1], dtick=0.25, tickformat=".0%")),
    "d:B:H_128 (avg)": ("Developmental entropy (bits)", 1 / np.log(2), dict(rangemode="tozero")),
    "m:B:H_128 (avg)": ("Mutational entropy (bits)", 1 / np.log(2), dict(rangemode="tozero")),
    "avg_genetic_distance": ("Genetic diversity (mean pairwise distance)", 1, dict(type="log", range=[-1, 3], tickvals=[0.1, 1, 10, 100, 1000])),
}


def load(folder: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generations (multiples of EVERY, > 0, reached by at least one seed) and column -> (seeds, generations), NaN
    after the end of an unfinished run."""
    runs = sorted((DATA / EXP / folder).glob("seed_*"), key=lambda d: int(d.name[5:]))
    tables = [load_run(d).metrics.dropna(subset=list(ROWS)).set_index("step")[list(ROWS)] for d in runs]
    gens = np.array(sorted(set.union(*(set(t.index) for t in tables))))
    gens = gens[(gens > 0) & (gens % EVERY == 0)]
    last = [int(t.index.max()) for t in tables]
    print(f"{folder}: {len(runs)} seeds, last generation " + ", ".join(map(str, last)))
    return gens, {c: np.stack([t[c].reindex(gens).to_numpy() * ROWS[c][1] for t in tables]) for c in ROWS}


def curves_figure(conditions: list[tuple[str, str, str, str]], legend_title: str | None = None):
    """conditions: (folder in data/annealing, label, color, dash). Mean over the seeds available at each
    generation (smoothed), band: std."""
    n = len(ROWS)
    fig = make_subplots(n, 1, shared_xaxes=True, vertical_spacing=0.07)
    for folder, label, color, dash in conditions:
        gens, y = load(folder)
        shown = gens >= START       # smoothed on the whole run, then cut
        for r, col in enumerate(ROWS, 1):
            mean, std = (smooth_log(gens, f(y[col], 0)) for f in (np.nanmean, np.nanstd))
            low = mean - std
            if ROWS[col][2].get("type") == "log":       # band cut at the bottom of the axis
                low = np.maximum(low, 10 ** ROWS[col][2]["range"][0])
            add_band(fig, gens[shown], mean[shown], low[shown], (mean + std)[shown], color,
                     label if r == 1 else None, row=r, col=1)
            fig.data[-1].line.dash = dash
            print(f"  {col}: " + ", ".join(f"{g}: {mean[gens == g][0]:.3g}" for g in (500, 1000, 10_000, 100_000)
                                          if g in gens))
    for r, (col, (title, _, yaxis)) in enumerate(ROWS.items(), 1):
        fig.add_vrect(x0=START, x1=WARMUP, fillcolor="#f0f0f0", line_width=0, layer="below", row=r, col=1)
        fig.update_yaxes(showgrid=True, **yaxis, row=r, col=1)
        fig.update_xaxes(**LOG_X, row=r, col=1)
        fig.add_annotation(text=title, x=0, y=1, xref="paper", yref=f"y{'' if r == 1 else r} domain",
                           xanchor="left", yanchor="bottom", yshift=6, showarrow=False,
                           font=dict(size=13, color=INK))
    fig.update_xaxes(title_text="Generation", row=n, col=1)
    return fig.update_layout(width=WIDTH, height=200 * n, margin=dict(t=70),
                             legend=dict(title_text=legend_title, orientation="h", x=1, xanchor="right",
                                         y=0.995, yanchor="top", yref="container"))


def main():
    colors = [MUTED] + ordered_colors(len(DECAYS) - 1, VIVID)
    fig = curves_figure([(f"decay={d}_sigma={SIGMA}", label, color, "solid")
                         for d, label, color in zip(DECAYS, LABELS, colors)], "Decay of σ<sub>mut</sub>")
    save(fig, "annealing_curves", f"data/{EXP}")


if __name__ == "__main__":
    main()
