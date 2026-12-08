"""Entropies on the genotype tree and in the maze of a run (default baseline_short seed 9):
plots/<run>/genetic_tree_entropies (png, html) and maze_entropies (pdf, png).

    uv run python -m scripts.sample_entropies data/baseline_short/seed_9      # first (<run>/sample_entropies.npz)
    uv run python -m scripts.figures.genetic_tree_entropies
    uv run python -m scripts.figures.genetic_tree_entropies --run data/baseline/seed_9 --times 500 1000 2000 5000 15000 \
        --window 500 --dot 4 --log-scale

--log-scale: generation axis in log scale from the end of the warmup (WARMUP; earlier points are not drawn, the PCA is
still fitted on the whole record). --times / --window: maze columns and the generations pooled up to each (enough for several samples); --dot: size of
the colored points (larger when samples are sparse).

genetic_tree_entropies: x generation, y first principal component of the projected genotypes (PCA fitted on the
population record, as tree.py). Grey: every occupant (population record, at most MAX_POINTS drawn at random);
colored: the sampled individuals at every generation where they are sampled, colored by H(D), H(M) (bits, shared
scale) and JS(D, M), one row each. Too many points for a vector PDF: png + html.
maze_entropies: columns = generations TIMES; the distinct individuals sampled in the WINDOW generations up to each,
at their descriptor (final position) in the maze, colored by H(D) (top) and H(M) (bottom).
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

from src.experiment import load_run
from src.figures.theme import INK, MUTED, SEQUENTIAL, SURFACE, WIDTH, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default

RUN = "data/baseline_short/seed_9"
MAX_POINTS = 200_000            # grey background
WARMUP = 500
TIMES = (500, 1000, 2000, 3500, 5000)
WINDOW = 50
ROWS = {"H_dev": "H(D)", "H_mut": "H(M)", "JS_dm": "JS(D, M)"}
DOT, BG_DOT = 2.5, 1.5          # px


def load_entropies(run) -> dict:
    with np.load(run.dir / "sample_entropies.npz") as f:
        return {k: f[k] for k in f.files}


def tree_figure(run, data: dict, dot: float = DOT, log: bool = False) -> go.Figure:
    pop = run.population
    t, niche = np.nonzero(pop["occupied"])
    keep = np.random.default_rng(0).choice(len(t), min(MAX_POINTS, len(t)), replace=False)
    t, niche = t[keep], niche[keep]
    pca = PCA(1, random_state=0)
    bg = pca.fit_transform(pop["genotypes"][t, niche].astype(np.float32))[:, 0]
    print(f"PC1: {pca.explained_variance_ratio_[0]:.3f} of the variance")
    pc = pca.transform(data["projection"].astype(np.float32))[:, 0]
    x, ind = data["sample_gen"], data["sample_individual"]
    order = np.random.default_rng(1).permutation(len(x))        # no generation systematically on top
    x, ind = x[order], ind[order]
    bg_gens = pop["gens"][t]
    if log:                                                     # from the end of the warmup
        x, ind = x[x >= WARMUP], ind[x >= WARMUP]
        bg, bg_gens = bg[bg_gens >= WARMUP], bg_gens[bg_gens >= WARMUP]

    h_max = float(max(np.percentile(data["H_dev"], 99.5), np.percentile(data["H_mut"], 99.5)))
    ranges = {"H_dev": (0, h_max), "H_mut": (0, h_max), "JS_dm": (0, 1)}
    fig = make_subplots(len(ROWS), 1, shared_xaxes=True, vertical_spacing=0.04)
    for r, (key, name) in enumerate(ROWS.items()):
        fig.add_scattergl(x=bg_gens, y=bg, mode="markers", hoverinfo="skip", showlegend=False,
                          marker=dict(size=BG_DOT, color="#e4e4e4", line_width=0), row=r + 1, col=1)
        lo, hi = ranges[key]
        bar = dict(len=0.6 / len(ROWS), y=1 - (r + 0.5) / len(ROWS), thickness=10, tickfont_size=10,
                   title=dict(text=name, font_size=11))
        fig.add_scattergl(x=x, y=pc[ind], mode="markers", showlegend=False, customdata=data[key][ind],
                          hovertemplate="gen %{x}: %{customdata:.2f}<extra></extra>",
                          marker=dict(size=dot, color=data[key][ind], cmin=lo, cmax=hi, colorscale=SEQUENTIAL,
                                      line_width=0, showscale=key != "H_mut", colorbar=bar if key != "H_mut" else None),
                          row=r + 1, col=1)
        if not log:
            fig.add_vrect(x0=0, x1=WARMUP, fillcolor="#f4f4f4", line_width=0, layer="below", row=r + 1, col=1)
        fig.add_annotation(text=name, x=0.01, y=1, xref="paper", yref=f"y{'' if r == 0 else r + 1} domain",
                           xanchor="left", yanchor="top", showarrow=False, font=dict(size=12, color=INK))
    fig.data[1].marker.colorbar.title.text = "H(D), H(M)<br>(bits)"
    fig.data[1].marker.colorbar.len = 1.6 / len(ROWS)
    fig.data[1].marker.colorbar.y = 1 - 1 / len(ROWS)
    last = int(x.max())
    if log:
        ticks = [g for g in (500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000) if g <= last]
        ticks += [] if last in ticks else [last]
        axis = dict(type="log", range=np.log10([WARMUP, last * 1.02]).tolist())
    else:
        step = 1000 if last <= 5000 else 2500
        ticks = list(range(0, last + 1, step))
        axis = dict(range=[0, last * 1.01])
    fig.update_xaxes(**axis, tickvals=ticks, ticktext=[f"{t / 1000:g}k" if t >= 1000 else str(t) for t in ticks],
                     showgrid=False)
    fig.update_xaxes(title_text="Generation", row=len(ROWS), col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="PC1", title_font_size=11)
    fig.update_layout(width=WIDTH, height=200 * len(ROWS) + 60, margin=dict(l=40, r=90, t=10, b=40))
    return fig


def maze_figure(run, data: dict, times=TIMES, window: int = WINDOW) -> go.Figure:
    geometry = task_geometry(run.experiment.task)
    rows = {"H_dev": "H(D)", "H_mut": "H(M)"}
    n = len(times)
    fig = make_subplots(len(rows), n, horizontal_spacing=0.01, vertical_spacing=0.02,
                        column_titles=[f"{t / 1000:g}k" if t >= 1000 else str(t) for t in times])
    h_max = float(max(np.percentile(data["H_dev"], 99.5), np.percentile(data["H_mut"], 99.5)))
    for c, t in enumerate(times):
        seen = np.unique(data["sample_individual"][(data["sample_gen"] > t - window) & (data["sample_gen"] <= t)])
        xy = data["descriptor"][seen]
        for r, key in enumerate(rows):
            order = np.argsort(data[key][seen])         # high values on top
            fig.add_scatter(x=xy[order, 0], y=xy[order, 1], mode="markers", showlegend=False, row=r + 1, col=c + 1,
                            marker=dict(size=4, color=data[key][seen][order], cmin=0, cmax=h_max,
                                        colorscale=SEQUENTIAL, line_width=0, showscale=r == 0 and c == n - 1,
                                        colorbar=dict(thickness=10, len=0.8, tickfont_size=10,
                                                      title=dict(text="Entropy<br>(bits)", font_size=11))))
            for x1, y1, x2, y2 in geometry["walls"]:
                fig.add_scatter(x=[x1, x2], y=[y1, y2], mode="lines", line=dict(color=INK, width=1), showlegend=False,
                                hoverinfo="skip", row=r + 1, col=c + 1)
            fig.add_scatter(x=geometry["start"][:1], y=geometry["start"][1:], mode="markers", showlegend=False,
                            marker=dict(size=5, color=SURFACE, line=dict(color=INK, width=1.5)), row=r + 1, col=c + 1)
    for r, name in enumerate(rows.values()):
        fig.add_annotation(text=name, x=0, y=0.5, xref="paper", yref=f"y{'' if r == 0 else r * n + 1} domain",
                           xanchor="right", xshift=-6, textangle=-90, showarrow=False, font=dict(size=11, color=INK))
    fig.add_annotation(text="Generation", x=0.5, y=1, xref="paper", yref="paper", yanchor="bottom", yshift=22,
                       showarrow=False, font=dict(size=11, color=MUTED))
    fig.update_annotations(selector=dict(text="Generation"), font_size=11)
    fig.update_xaxes(range=[0, 1], visible=False)
    fig.update_yaxes(range=[0, 1], visible=False)
    panel = (WIDTH - 110) / n
    fig.update_layout(width=WIDTH, height=int(2 * panel + 70), margin=dict(l=28, r=80, t=50, b=10))
    return fig


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=RUN)
    p.add_argument("--times", type=int, nargs="+", default=TIMES)
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--dot", type=float, default=DOT)
    p.add_argument("--log-scale", action="store_true")
    args = p.parse_args()
    RUN = args.run
    run = load_run(RUN)
    data = load_entropies(run)
    print(f"{len(data['birth'])} individuals, {len(data['sample_gen'])} sample rows")
    fig = tree_figure(run, data, args.dot, args.log_scale)
    save(fig, "genetic_tree_entropies", RUN, formats=("png",), scale=4)
    save(fig.update_layout(width=1400, height=1000), "genetic_tree_entropies", RUN, formats=("html",))
    save(maze_figure(run, data, args.times, args.window), "maze_entropies", RUN)
