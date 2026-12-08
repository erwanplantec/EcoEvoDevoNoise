"""Entropy of the developmental and mutational distributions over time, log time: plots/baseline_long/entropies.

    uv run python -m scripts.figures.entropies

From the training log (`evaluation`: every 100 generations, 32 genotypes drawn from the repertoire, each developed 64
times / mutated 64 times and developed once; entropy of the descriptors over the 128 CVT cells of
src/qd/evaluation.py), mean over the 32 genotypes, converted to bits (max log2(64) = 6: 64 points in distinct cells).
Line: mean over the seeds, band: std; smoothed in log time like species_interactions.py.
"""
import numpy as np
import plotly.graph_objects as go

from scripts.figures.species_interactions import smooth_log
from src.experiment import load_run
from src.figures.theme import DATA, DEV, HALF, MUT, MUTED, add_band, figure, legend_on_top, save

EXP = "baseline_long"
WARMUP = 500
START = 400             # first generation shown: the warmup is cut, its last 100 generations stay (grey)
EVERY = 100             # generations kept (the GA evaluates every 10)
COLUMNS = {"d:B:H_128 (avg)": ("Developmental", DEV), "m:B:H_128 (avg)": ("Mutational", MUT)}
LOG_X = dict(type="log", range=np.log10([START, 100_000]), tickvals=[500, 1000, 2000, 5000, 10_000, 20_000, 50_000,
             100_000], ticktext=["500", "1k", "2k", "5k", "10k", "20k", "50k", "100k"])


def load(exp: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generations (multiples of EVERY, > 0, common to all seeds) and column -> (seeds, generations) entropies in
    bits."""
    runs = sorted((DATA / exp).glob("seed_*"), key=lambda d: int(d.name[5:]))
    tables = [load_run(d).metrics.dropna(subset=list(COLUMNS)).set_index("step")[list(COLUMNS)] / np.log(2)
              for d in runs]
    gens = np.array(sorted(set.intersection(*(set(t.index) for t in tables))))
    gens = gens[(gens > 0) & (gens % EVERY == 0)]
    print(f"{exp}: {len(runs)} seeds, {len(gens)} evaluations, generations {gens[0]}-{gens[-1]}")
    return gens, {c: np.stack([t.loc[gens, c].to_numpy() for t in tables]) for c in COLUMNS}


def entropy_figure(conditions: dict[str, tuple[str, np.ndarray, dict]], y_range=(0.5, 4),
                   width: int = round(1.3 * HALF)) -> go.Figure:
    """conditions: name -> (dash, gens, entropies of `load`). Mean over seeds (smoothed), band: std."""
    fig = figure("Generation", "Entropy (bits)", width=width, height=300,
                 xaxis=LOG_X, yaxis=dict(range=list(y_range), dtick=0.5))
    fig.add_vrect(x0=START, x1=WARMUP, fillcolor="#f0f0f0", line_width=0, layer="below")     # end of the warmup
    several = len(conditions) > 1
    for condition, (dash, gens, y) in conditions.items():
        for col, (name, color) in COLUMNS.items():
            mean, std = smooth_log(gens, y[col].mean(0)), smooth_log(gens, y[col].std(0))
            shown = gens >= START       # smoothed on the whole run, then cut
            add_band(fig, gens[shown], mean[shown], (mean - std)[shown], (mean + std)[shown], color,
                     None if several else name)
            fig.data[-1].line.dash = dash
            print(condition, name, {g: round(float(mean[gens == g][0]), 2) for g in (500, 1000, 5000, 15_000,
                                                                                     100_000) if g in gens})
    if several:     # legend: colors for the distributions, line styles for the conditions
        for name, color in COLUMNS.values():
            fig.add_scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color=color, width=2))
        for condition, (dash, _, _) in conditions.items():
            fig.add_scatter(x=[None], y=[None], mode="lines", name=condition,
                            line=dict(color=MUTED, dash=dash, width=2))
        return fig.update_layout(height=340, margin=dict(b=80),      # too long for the line of the title
                                 legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.3, yanchor="top"))
    return legend_on_top(fig)


if __name__ == "__main__":
    gens, y = load(EXP)
    save(entropy_figure({"MAP-Elites": ("solid", gens, y)}), "entropies", f"data/{EXP}")
