"""Counterfactual matrices: plots/<exp>/counterfactual_matrices.

    uv run python -m scripts.figures.counterfactual_matrices [--exp baseline] [--gens 500 1000 5000 15000]
    uv run python -m scripts.figures.counterfactual_matrices --exp baseline_long
    uv run python -m scripts.figures.counterfactual_matrices --exp epigenetic_noise --by-combo [--gen 15000]

--by-combo (sweep experiments): one column per combo of sweep.yaml, at generation --gen; output
counterfactual_matrices_<gen>. Combos computed with a --dev-ref (no developmental noise of their own, see
scripts/counterfactual.py): developmental factors of that absolute sigma, originals framed at factor 0.

--gens: default, those of GENS computed for all the seeds.
--region beyond: only the genotypes whose descriptor (final position) is beyond the corridor, in the upper-right
chamber or the top corridor of the standard maze (`beyond_corridor`); --region corridor: the others. Output
counterfactual_matrices_<region>; column titles give the number of genotypes (all seeds), generations with fewer
than MIN_GENOTYPES are left out. Fine grids (more than MAX_LABELS values): tick labels at
the powers of ten and 0 only.

Results of scripts/counterfactual.py (src/analysis/noise_counterfactual.py). Each panel: x developmental (epigenetic)
noise, y mutation strength, as factors of the run's values (evenly spaced cells: log-like, with 0 first); the row
mutation 0 is the developmental distribution, the others the mutational distributions. Rows: entropy (bits), Jensen-
Shannon divergence to the original mutational distribution M0 (all cells, the developmental distributions included);
originals framed: D0 (mutation 0) and M0 (mutation 1), developmental noise 1.
Mean over the sampled genotypes and the seeds. Columns: generations. Jet colorscale, one per row.
Cells are drawn as filled polygons (128 color bins): a heatmap is an image in a PDF, which viewers blur when they scale it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from plotly.colors import get_colorscale, sample_colorscale
from plotly.subplots import make_subplots

from src.analysis.noise_counterfactual import load
from src.experiment import find_runs
from src.figures.theme import INK, MUTED, WIDTH, save

ROWS = {"H": "Entropy (bits)", "JS_M0": "JS divergence<br>to original M"}


JET = get_colorscale("Jet")
MAX_LABELS = 10
N_COLORS = 128          # color bins of the cells
DTICK = {"H": 1, "JS_M0": 0.3}       # colorbar ticks
GENS = (500, 1000, 5000, 15_000, 50_000, 100_000)


MIN_GENOTYPES = 10


def beyond_corridor(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Standard maze (descriptor space): above the wall (0.435, 0.55)-(1, 0.25), extended to the vertical wall x = 0.25
    (upper-right chamber), or above the walls (0, 0.8)-(0.25, 0.75)-(0.66, 0.875), extended to x = 1 (top corridor)."""
    right = (x > 0.25) & (y > 0.25 + (1 - x) * 0.3 / 0.565)
    top = y > np.where(x < 0.25, 0.8 - 0.05 * x / 0.25, 0.75 + 0.125 * (x - 0.25) / 0.41)
    return right | top


def label(f: float) -> str:
    return f"{f:g}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="baseline")
    p.add_argument("--gens", type=int, nargs="+", default=None)
    p.add_argument("--region", choices=("all", "beyond", "corridor"), default="all")
    p.add_argument("--by-combo", action="store_true", help="columns: combos of the sweep, at --gen")
    p.add_argument("--gen", type=int, default=15_000, help="generation of --by-combo")
    args = p.parse_args()

    source = f"data/{args.exp}"
    if args.by_combo:
        args.gens = [args.gen]
        combos = [c["name"] for c in yaml.safe_load((Path(source) / "sweep.yaml").read_text())]
        runs = {c: find_runs(Path(source) / c) for c in combos}
        df = pd.concat([load(r).assign(seed=f"{c}/{r.name}", col=c) for c, rs in runs.items() for r in rs],
                       ignore_index=True)
        ref = {c: yaml.safe_load((rs[0] / "counterfactual" / "settings.yaml").read_text()).get("dev_ref")
               for c, rs in runs.items()}
    else:
        df = pd.concat([load(r).assign(seed=r.name) for r in find_runs(source)], ignore_index=True)
    if args.gens is None:
        args.gens = sorted(set(GENS).intersection(*(set(d.gen) for _, d in df.groupby("seed"))))
    df = df[df.gen.isin(args.gens)]
    if args.region != "all":
        inside = beyond_corridor(df.desc_x.to_numpy(), df.desc_y.to_numpy())
        df = df[inside if args.region == "beyond" else ~inside]
    counts = df.groupby("gen").size() // df.groupby("gen")[["dev_factor", "mut_factor"]].apply(
        lambda d: d.drop_duplicates().shape[0])
    args.gens = [g for g in args.gens if counts.get(g, 0) >= MIN_GENOTYPES]
    print({g: int(counts.get(g, 0)) for g in sorted(counts.index)})
    dev_f, mut_f = sorted(df.dev_factor.unique()), sorted(df.mut_factor.unique())
    print(f"{df.seed.nunique()} seeds, {len(df) // (len(dev_f) * len(mut_f))} genotypes")
    if args.by_combo:       # columns: combos
        mean = df.groupby(["col", "dev_factor", "mut_factor"])[list(ROWS)].mean()
        cols = combos
        orig_dev = {c: 0.0 if ref[c] is not None else 1.0 for c in combos}
        titles = [(f"σ = {float(c[6:]):g}" if c.startswith("sigma=") else c) + ("" if ref[c] is None else
                  f"<br><sup>× {ref[c]:g} (absolute)</sup>") for c in combos]
    else:                   # columns: generations
        mean = df.groupby(["gen", "dev_factor", "mut_factor"])[list(ROWS)].mean()
        cols = args.gens
        orig_dev = {g: 1.0 for g in cols}
        titles = [(f"{g // 1000}k" if g >= 1000 else str(g))
                  + ("" if args.region == "all" else f"<br><sup>n = {counts[g]}</sup>") for g in cols]

    n = len(cols)
    fig = make_subplots(len(ROWS), n, horizontal_spacing=0.02, vertical_spacing=0.1, column_titles=titles)
    for r, (metric, name) in enumerate(ROWS.items()):
        z_all = mean[metric]
        lo, hi = float(z_all.min()), float(z_all.max())
        for c, gen in enumerate(cols):
            z = z_all.loc[gen].unstack("dev_factor").loc[mut_f, dev_f].to_numpy()    # rows: mutation
            # cells: filled polygons, one trace per color bin (vector in a PDF, fast with many cells)
            bins = np.round((z - lo) / (hi - lo) * (N_COLORS - 1)).astype(int)
            for b in np.unique(bins):
                xs, ys = [], []
                for yi, xi in zip(*np.nonzero(bins == b)):
                    xs += [xi - 0.5, xi + 0.5, xi + 0.5, xi - 0.5, xi - 0.5, None]
                    ys += [yi - 0.5, yi - 0.5, yi + 0.5, yi + 0.5, yi - 0.5, None]
                color = sample_colorscale(JET, [b / (N_COLORS - 1)])[0]
                fig.add_scatter(x=xs, y=ys, fill="toself", mode="lines", fillcolor=color,
                                line=dict(color=color, width=0.3), hoverinfo="skip", showlegend=False,
                                row=r + 1, col=c + 1)
            # invisible markers: hover (html) and the colorbar
            yy, xx = np.meshgrid(np.arange(len(mut_f)), np.arange(len(dev_f)), indexing="ij")
            fig.add_scatter(x=xx.ravel(), y=yy.ravel(), mode="markers", row=r + 1, col=c + 1, showlegend=False,
                            customdata=np.c_[np.array(dev_f)[xx.ravel()], np.array(mut_f)[yy.ravel()], z.ravel()],
                            hovertemplate="dev ×%{customdata[0]:.3g}, mut ×%{customdata[1]:.3g}: "
                                          "%{customdata[2]:.2f}<extra></extra>",
                            marker=dict(size=1, opacity=0, color=z.ravel(), cmin=lo, cmax=hi, colorscale=JET,
                                        showscale=c == n - 1,
                                        colorbar=dict(len=0.42, y=0.78 - 0.55 * r, thickness=10, tickfont_size=10, dtick=DTICK[metric],
                                                      title=dict(text=name, font_size=11))))
            for y0 in ((0, 1) if metric == "H" else (1,)):      # originals: D0 and M0, developmental noise 1
                yi, xi = mut_f.index(float(y0)), dev_f.index(orig_dev[gen])
                fig.add_shape(type="rect", x0=xi - 0.5, x1=xi + 0.5, y0=yi - 0.5, y1=yi + 0.5,
                              line=dict(color=INK, width=1.5), row=r + 1, col=c + 1)
    fig.update_annotations(font_size=12)        # column titles
    fig.update_xaxes(tickfont_size=9, showgrid=False, zeroline=False, showline=False,
                     range=[-0.5, len(dev_f) - 0.5])
    fig.update_yaxes(tickfont_size=9, showgrid=False, zeroline=False, showline=False,
                     range=[-0.5, len(mut_f) - 0.5])
    def ticks(values) -> dict:
        shown = [i for i, f in enumerate(values) if len(values) <= MAX_LABELS or f == 0
                 or (np.isclose(np.log10(f), round(np.log10(f))) and i > 1)]     # not next to 0
        return dict(tickvals=shown, ticktext=[label(values[i]) for i in shown])
    fig.update_xaxes(**ticks(dev_f))
    fig.update_yaxes(**ticks(mut_f))
    fig.update_xaxes(tickangle=0)
    fig.add_annotation(text="Developmental noise (×)", x=0.5, y=0, xref="paper", yref="paper", yanchor="top",
                       yshift=-28, showarrow=False, font=dict(size=11, color=MUTED))
    fig.add_annotation(text=f"Developmental noise of the run, generation {args.gen // 1000}k" if args.by_combo
                       else "Generation", x=0.5, y=1, xref="paper", yref="paper", yanchor="bottom",
                       yshift=22 if args.region == "all" else 36, showarrow=False, font=dict(size=11, color=MUTED))
    fig.update_yaxes(title_text="Mutation (×)", title_font_size=11, col=1)
    for c in range(2, n + 1):
        fig.update_yaxes(showticklabels=False, col=c)
    for r in range(1, len(ROWS)):
        fig.update_xaxes(showticklabels=False, row=r)
    panel = (WIDTH - 140) / n
    fig.update_layout(width=WIDTH, height=int(len(ROWS) * panel + 120), margin=dict(l=60, r=90, t=50 if args.region == "all" else 64, b=50))
    name = "counterfactual_matrices" + ("" if args.region == "all" else f"_{args.region}") \
        + (f"_{args.gen}" if args.by_combo else "")
    save(fig, name, source)
    save(fig, name, source, formats=("html",))
