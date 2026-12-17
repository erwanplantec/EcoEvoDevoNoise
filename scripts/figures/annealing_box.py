"""Final H(d), H(m) and coverage for every decay rate of the mutation size, with (top) and without (bottom)
developmental noise: plots/annealing/annealing_box.

    uv run python -m scripts.figures.annealing_box

At generation GEN, runs of data/annealing/decay=<D>_sigma=<S>/ (as annealing_curves.py, unsmoothed; runs that have
not reached GEN are left out). One point per seed, bar: mean over the seeds (style of conditions.py /
entropies_ga_box.py). Decay on x; two y axes on the left of each panel: entropy (bits, inner) and coverage (outer),
whose grids coincide (0-4 bits, 0-100 %).
"""
import numpy as np

from scripts.figures.annealing_curves import DECAYS, EXP, LABELS, load
from src.figures.theme import AQUA, DEV, INK, MUT, WIDTH, figure, rgba, save

GEN = 100_000
COLUMNS = {        # column -> (name, color, entropy (True) or coverage axis)
    "d:B:H_128 (avg)": ("<i>H</i>(<b>d</b>)", DEV, True),
    "m:B:H_128 (avg)": ("<i>H</i>(<b>m</b>)", MUT, True),
    "coverage": ("Coverage", AQUA, False),
}
PANELS = [("0.05", "With developmental noise (σ = 0.05)"), ("0.0", "Without developmental noise (σ = 0)")]
LEFT = 0.07         # start of the plot area (paper), room for the outer axes
GAP = 0.14          # between the two panels (paper)


def main():
    rng = np.random.default_rng(0)
    height = (1 - GAP) / len(PANELS)
    fig = figure(width=WIDTH, height=540, margin=dict(l=50, b=40, t=80))
    ticks = [g * (len(COLUMNS) + 1) + 1 for g in range(len(DECAYS))]
    for p, (sigma, title) in enumerate(PANELS):
        top = 1 - p * (height + GAP)
        xa, ya, ca = (f"{a}{'' if n == 1 else n}" for a, n in (("x", p + 1), ("y", 2 * p + 1), ("y", 2 * p + 2)))
        last = p == len(PANELS) - 1
        fig.update_layout({
            f"xaxis{p + 1 if p else ''}": dict(domain=[LEFT, 1], anchor=ya, range=[-1, ticks[-1] + 2],
                                               tickvals=ticks, ticktext=LABELS, showticklabels=last,
                                               showgrid=False, matches=None if not p else "x",
                                               title_text="Decay of σ<sub>mut</sub>" if last else None),
            f"yaxis{2 * p + 1 if p else ''}": dict(domain=[max(top - height, 0), top], anchor=xa, range=[0, 4], dtick=1,
                                                   showgrid=True, tickfont_color=INK),
            f"yaxis{2 * p + 2}": dict(range=[0, 1], dtick=0.25, tickformat=".0%", overlaying=ya, side="left",
                                      anchor="free", position=0, automargin=False, showgrid=False,
                                      showline=False, tickfont_color=AQUA),
        })
        fig.add_annotation(text=f'<span style="color:{AQUA}">Coverage</span>   Entropy (bits)', xref="paper",
                           yref="paper", x=0, y=top, xanchor="left", xshift=-44, yanchor="bottom", yshift=10,
                           showarrow=False, font=dict(size=14, color=INK))
        fig.add_annotation(text=title, xref="paper", yref="paper", x=(LEFT + 1) / 2, y=top, xanchor="center",
                           yanchor="bottom", yshift=10, showarrow=False, font=dict(size=13, color=INK))
        for g, decay in enumerate(DECAYS):
            gens, y = load(f"decay={decay}_sigma={sigma}")
            i = int(np.flatnonzero(gens == GEN)[0])
            for j, (col, (name, color, entropy)) in enumerate(COLUMNS.items()):
                v, x = y[col][:, i], ticks[g] - 1 + j
                v = v[np.isfinite(v)]
                axes = dict(xaxis=xa, yaxis=ya if entropy else ca)
                fig.add_scatter(x=x + rng.uniform(-0.2, 0.2, len(v)), y=v, mode="markers", showlegend=False,
                                marker=dict(color=rgba(color, 0.5), size=5), **axes)
                fig.add_scatter(x=[x - 0.35, x + 0.35], y=[v.mean()] * 2, mode="lines", name=name,
                                line=dict(color=color, width=3), showlegend=p == 0 and g == 0, **axes)
                print(f"sigma={sigma} decay={decay} {name}: {v.mean():.3f} ± {v.std(ddof=1):.3f} (n = {len(v)})")
            if g:
                fig.add_shape(type="line", xref=xa, yref=f"{ya} domain", x0=ticks[g] - 2, x1=ticks[g] - 2, y0=0,
                              y1=1, line=dict(color="#e2e2e2", width=1), layer="below")
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=0.995, yanchor="top", yref="container", itemwidth=30,
                                  font_size=12))
    save(fig, "annealing_box", f"data/{EXP}")


if __name__ == "__main__":
    main()
