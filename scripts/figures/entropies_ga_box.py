"""Entropies of entropies.py at generation 15,000, MAP-Elites (baseline_long) vs GA: plots/entropies_ga_box.

    uv run python -m scripts.figures.entropies_ga_box

One point per seed: mean over the 32 genotypes evaluated at that generation, in bits; bar: mean over the seeds (style
of conditions.py). Not only the repertoire differs: configs/ga.yml uses `fitness: target`, baseline_long
`fitness: energy`.
"""
import numpy as np
from scipy.stats import mannwhitneyu

from scripts.figures.entropies import COLUMNS, EXP, load
from src.figures.theme import HALF, MUTED, figure, rgba, save

GEN = 15_000
CONDITIONS = {"MAP-Elites": EXP, "GA": "ga"}
SYMBOLS = {"d:B:H_128 (avg)": r"$H(\mathbf{d})$", "m:B:H_128 (avg)": r"$H(\mathbf{m})$"}    # tick labels (MathJax)


def main():
    values = {}         # (condition, column) -> (seeds,)
    for condition, exp in CONDITIONS.items():
        gens, y = load(exp)
        for col in COLUMNS:
            values[condition, col] = y[col][:, int(np.flatnonzero(gens == GEN)[0])]
    rng = np.random.default_rng(0)
    fig = figure(y=f"Entropy at generation {GEN:,} (bits)".replace(",", " "), width=HALF, height=250,
                 showlegend=False, margin_b=56, yaxis=dict(range=[0, 4], dtick=1))
    x, ticks, labels = 0.0, [], []
    for i, condition in enumerate(CONDITIONS):
        start = x
        for col, (name, color) in COLUMNS.items():
            v = values[condition, col]
            fig.add_scatter(x=x + rng.uniform(-0.15, 0.15, len(v)), y=v, mode="markers",
                            marker=dict(color=rgba(color, 0.5), size=6))
            fig.add_scatter(x=[x - 0.28, x + 0.28], y=[v.mean()] * 2, mode="lines", line=dict(color=color, width=3))
            ticks.append(x)
            labels.append(SYMBOLS[col])
            x += 1
        fig.add_annotation(text=condition, x=(start + x - 1) / 2, y=0, yref="paper", yanchor="top", yshift=-27,
                           showarrow=False, font=dict(size=13, color=MUTED))
        if i < len(CONDITIONS) - 1:
            fig.add_vline(x=x - 0.25, line=dict(color="#c2c2c2", width=1))
            x += 0.5
    for col, (name, _) in COLUMNS.items():
        stat = mannwhitneyu(values["MAP-Elites", col], values["GA", col])
        print(f"{name}: " + ", ".join(f"{c} {values[c, col].mean():.2f} ± {values[c, col].std(ddof=1):.2f}"
                                      for c in CONDITIONS)
              + f" (mean ± std, bits); Mann-Whitney U = {stat.statistic:.0f}, p = {stat.pvalue:.1e}")
    fig.update_xaxes(range=[-0.75, x - 0.25], tickvals=ticks, ticktext=labels, tickangle=0, automargin=False)
    save(fig, "entropies_ga_box")


if __name__ == "__main__":
    main()
