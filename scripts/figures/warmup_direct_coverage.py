"""Final coverage for each warmup length, hypernetwork (indirect, data/warmup) vs direct encoding
(data/direct_warmup, sigma_epigenetic 0.01): plots/warmup_direct_coverage.

    uv run python -m scripts.figures.warmup_direct_coverage

Coverage at generation GENS of every seed (style of conditions.py): one point per seed, bar = mean over the seeds.
Warmup on x, the two encodings side by side (indirect: hypernetwork). Size and margins: PANEL of variation_channelling.py (900 x 300 px, stacked with other
panels). Printed: mean ± std per condition and a two-sided Mann-Whitney U test
of indirect vs direct at each warmup.
"""
import numpy as np
from scipy import stats

from scripts.figures.conditions import GENS, final_coverage
from scripts.figures.variation_channelling import PANEL, panel
from src.figures.theme import AQUA, MUTED, VIOLET, figure, rgba, save

WARMUPS = (500, 1000, 2000, 4000)
ENCODINGS = {"Indirect": ("warmup", AQUA), "Direct": ("direct_warmup", VIOLET)}
OFFSET = 0.2        # of each encoding from the warmup tick


def main():
    rng = np.random.default_rng(0)
    fig = figure(x="Warmup (generations)", y="Final coverage", **PANEL,
                 yaxis=dict(range=[0, 1], dtick=0.25, tickformat=".0%"),
                 xaxis=dict(range=[-0.6, len(WARMUPS) - 0.4], tickvals=list(range(len(WARMUPS))),
                            ticktext=[str(w) for w in WARMUPS], showgrid=False),
                 legend=dict(orientation="h", x=1, xanchor="right", y=1, yanchor="bottom"))
    for i, w in enumerate(WARMUPS):
        values = {}
        for j, (name, (exp, color)) in enumerate(ENCODINGS.items()):
            v = values[name] = final_coverage(f"{exp}/warmup={w}")
            x = i + (2 * j - 1) * OFFSET
            fig.add_scatter(x=x + rng.uniform(-0.08, 0.08, len(v)), y=v, mode="markers", showlegend=False,
                            marker=dict(color=rgba(color, 0.5), size=6), hoverinfo="y")
            fig.add_scatter(x=[x - 0.15, x + 0.15], y=[v.mean()] * 2, mode="lines", name=name,
                            line=dict(color=color, width=3), showlegend=i == 0)
            print(f"warmup={w} {name}: {v.mean():.3f} ± {v.std(ddof=1):.3f} (n = {len(v)})")
        a, b = values.values()
        print(f"warmup={w}: Mann-Whitney U p = {stats.mannwhitneyu(a, b).pvalue:.2g}")
        if i:
            fig.add_vline(x=i - 0.5, line=dict(color="#e2e2e2", width=1), layer="below")
    fig.update_layout(legend_font_color=MUTED)
    save(panel(fig), "warmup_direct_coverage")


if __name__ == "__main__":
    main()
