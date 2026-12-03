"""Final coverage of the baseline, the noise levels and the warmup lengths: plots/conditions_coverage.

    uv run python -m scripts.figures.conditions
"""
import numpy as np

from src.figures.theme import AQUA, DATA, HALF, MUTED, NOISE, WARMUP, figure, ordered_colors, rgba, save
from src.log import read_metrics

GENS = 15_000
PARTS = [       # title, colorscale, {label: folder in data/}
    ("Baseline", [[0, AQUA], [1, AQUA]], {"": "baseline"}),
    ("Developmental noise σ", NOISE,       # without 0.05: same config as the baseline
     {s: f"epigenetic_noise/sigma={f}" for s, f in [("0", "0.0"), ("0.001", "0.001"), ("0.01", "0.01"),
                                                    ("0.1", "0.1"), ("0.5", "0.5")]}),
    ("Warmup (generations)", WARMUP,        # without 500: same config as the baseline
     {str(w): f"warmup/warmup={w}" for w in (1000, 2000, 4000)}),
]


def final_coverage(folder: str) -> np.ndarray:
    """Coverage at generation GENS, one value per seed."""
    values = []
    for run in sorted((DATA / folder).glob("seed_*")):
        last = [r["coverage"] for r in read_metrics(run) if r["step"] == GENS and "coverage" in r]
        if last:
            values.append(last[-1])
        else:
            print(f"skipped, not at generation {GENS}: {run}")
    return np.array(values)


def main():
    rng = np.random.default_rng(0)
    fig = figure(y="Final coverage", width=round(1.3 * HALF), height=250, showlegend=False,
                 margin_b=56,       # room for the part names; same axis position as the coverage panel of fig2
                 yaxis=dict(range=[0, 1], dtick=0.25, tickformat=".0%"))
    x, ticks, labels = 0.0, [], []
    for i, (title, scale, conditions) in enumerate(PARTS):
        start = x
        for (label, folder), color in zip(conditions.items(), ordered_colors(len(conditions), scale)):
            v = final_coverage(folder)
            print(f"{folder}: n = {len(v)}, mean = {v.mean():.3f}, std = {v.std(ddof=1):.3f}, "
                  f"min = {v.min():.3f}, max = {v.max():.3f}")
            if i == 0:
                fig.add_hline(y=v.mean(), line=dict(color=rgba(color, 0.6), width=1, dash="dot"), layer="below")
            fig.add_scatter(x=x + rng.uniform(-0.15, 0.15, len(v)), y=v, mode="markers",
                            marker=dict(color=rgba(color, 0.5), size=6))
            fig.add_scatter(x=[x - 0.28, x + 0.28], y=[v.mean()] * 2, mode="lines", line=dict(color=color, width=3))
            ticks.append(x)
            labels.append(label)
            x += 1
        fig.add_annotation(text=title, x=(start + x - 1) / 2, y=0, yref="paper", yanchor="top", yshift=-27,
                           showarrow=False, font=dict(size=13, color=MUTED))
        if i < len(PARTS) - 1:
            fig.add_vline(x=x - 0.25, line=dict(color="#c2c2c2", width=1))
            x += 0.5
    fig.update_xaxes(range=[-0.75, x - 0.25], tickvals=ticks, ticktext=labels, automargin=False)
    save(fig, "conditions_coverage")


if __name__ == "__main__":
    main()
