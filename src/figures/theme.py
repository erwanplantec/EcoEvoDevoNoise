"""Plotly theme shared by all figures, and where figures are saved.

    from src.figures.theme import AQUA, figure, save
    fig = figure(y="Coverage", x="Generation")
    fig.add_scatter(x=..., y=..., line_color=AQUA)
    save(fig, "coverage", "data/baseline")      # plots/baseline/coverage.{pdf,png}
    save(fig, "coverage_vs_noise")              # several experiments: plots/coverage_vs_noise.{pdf,png}

Importing the module makes the theme the plotly default.
"""
from pathlib import Path
from typing import Sequence

import plotly.graph_objects as go
import plotly.io as pio
from kaleido import PageGenerator
from PIL import Image
from plotly.colors import get_colorscale, sample_colorscale

# Neutrals
INK, MUTED, AXIS, GRID, SURFACE = "#191919", "#666666", "#333333", "#ececec", "#ffffff"
CLEAR = "rgba(0,0,0,0)"  # background of all the figures; SURFACE: marks meant to look white
EMPTY = "#f4f4f4"       # empty niches

# Developmental / mutational distributions (FiveThirtyEight blue / red); not used for anything else
DEV, MUT = "#008fd5", "#fc4f30"

# Unordered conditions: always in this order, never cycled. Checked for colorblind readers between neighbours;
# only the first 3 are safe in any arrangement (scatter) and next to both DEV and MUT.
AQUA, VIOLET, YELLOW, GREEN, MAGENTA = CATEGORICAL = ["#00b894", "#6a4ce2", "#f2a600", "#008a17", "#ee7fac"]

# Magnitudes (continuous), e.g. fitness maps
SEQUENTIAL = get_colorscale("Viridis")
# Ordered conditions: the hue also shifts, to tell neighbouring lines apart
ORDERED = [[i / 4, c] for i, c in enumerate(["#52c4b0", "#2f9fd6", "#2b6bd0", "#4038a8", "#24124f"])]
# Swept parameters with their own ramp, light = low: ordered_colors(n, NOISE)
NOISE = [[i / 4, c] for i, c in enumerate(["#b3a0f2", "#8f74ea", "#6a4ce2", "#4a2cb0", "#2a1570"])]     # violet
WARMUP = [[i / 2, c] for i, c in enumerate(["#f5a300", "#f07000", "#c94a00"])]                          # orange
TREE = ORDERED           # genotype trees, colored by generation
DIVERGING = [[0, "#1757ac"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08a8a"], [1, "#b32a2b"]]

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
# Sizes in px, 96 px = 1 inch on paper (12 px text = 9 pt). Include the PDFs at 100% to keep the text size.
WIDTH, HEIGHT = 672, 320        # full page width (7 in)
HALF, THIRD = WIDTH // 2, WIDTH // 3    # panels side by side

ROOT = Path(__file__).resolve().parents[2]
DATA, PLOTS = ROOT / "data", ROOT / "plots"

_axis = dict(showgrid=False, zeroline=False, showline=True, ticks="", ticklabelstandoff=6, automargin=True,
             gridcolor=GRID, gridwidth=1, linecolor=AXIS, linewidth=1.5,
             tickfont=dict(size=12, color=MUTED), title=dict(font=dict(size=13, color=MUTED), standoff=10))
_axis3d = dict(showbackground=False, showgrid=True, gridcolor=GRID, zeroline=False, showline=True,
               linecolor=AXIS, linewidth=2, showspikes=False, tickfont=dict(size=11, color=MUTED), title=dict(font=dict(size=13, color=MUTED)))

# kaleido 1.5.2 prints PDFs with 0.1 in page margins: the figure is shrunk and shifted, and wide ones are cut at the
# bottom. A margin set in CSS takes precedence. (Its own body style is invalid CSS, hence the second rule.)
PageGenerator.header += "<style>@page { margin: 0; } body { margin: 0; padding: 0; }</style>\n"

pio.templates["ednn"] = go.layout.Template(
    layout=dict(
        width=WIDTH, height=HEIGHT, margin=dict(l=12, r=20, t=44, b=12),
        font=dict(family=FONT, size=13, color=INK),
        paper_bgcolor=CLEAR, plot_bgcolor=CLEAR,
        colorway=CATEGORICAL, colorscale=dict(sequential=SEQUENTIAL, diverging=DIVERGING),
        xaxis=_axis, yaxis={**_axis, "showgrid": True},
        scene=dict(bgcolor=CLEAR, xaxis=_axis3d, yaxis=_axis3d, zaxis=_axis3d),
        legend=dict(font=dict(size=12, color=MUTED), title=dict(font=dict(size=12, color=MUTED)),
                    bgcolor="rgba(0,0,0,0)", itemwidth=30, tracegroupgap=0),
        coloraxis=dict(colorbar=dict(thickness=8, len=0.6, outlinewidth=0, ticks="",
                                     tickfont=dict(size=11, color=MUTED))),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=GRID, font=dict(family=FONT, size=12, color=INK)),
        hovermode="closest"),
    data=dict(scatter=[dict(line=dict(width=2, shape="linear"), marker=dict(size=8))]))
pio.templates.default = "ednn"


def figure(x: str | None = None, y: str | None = None, **layout) -> go.Figure:
    """Empty figure; `y` is written horizontally above the axis rather than rotated along it."""
    fig = go.Figure(layout=layout)
    fig.update_xaxes(title_text=x)
    if y is not None:
        fig.add_annotation(text=y, xref="paper", yref="paper", x=0, y=1, xanchor="left", yanchor="bottom",
                           yshift=14, showarrow=False, font=dict(size=14, color=INK))
    return fig


def legend_on_top(fig: go.Figure) -> go.Figure:
    """Legend in one row, on the line of the y title, right aligned (up to ~4 short names)."""
    return fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1, yanchor="bottom"))


def ordered_colors(n: int, scale: list = ORDERED) -> list[str]:
    """Colors of n ordered conditions (values of a swept parameter), light to dark."""
    return sample_colorscale(scale, [i / (n - 1) for i in range(n)]) if n > 1 else [scale[0][1]]


def rgba(color: str, alpha: float) -> str:
    """Hex or rgb() color with an opacity (for bands)."""
    if color.startswith("#"):
        r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    else:
        r, g, b = color[color.index("(") + 1:-1].split(",")[:3]
    return f"rgba({r},{g},{b},{alpha})"


def add_band(fig: go.Figure, x, mean, low, high, color: str, name: str | None = None, **kwargs) -> go.Figure:
    """Line with a light band between `low` and `high`."""
    x, low, high = list(x), list(low), list(high)
    fig.add_scatter(x=x + x[::-1], y=high + low[::-1], fill="toself", fillcolor=rgba(color, 0.12),
                    line_width=0, mode="lines", hoverinfo="skip", showlegend=False, **kwargs)
    fig.add_scatter(x=x, y=list(mean), mode="lines", line_color=color, name=name,
                    showlegend=name is not None, **kwargs)
    return fig


def enlarge(fig: go.Figure, k: float) -> go.Figure:
    """Text, lines and markers k times their theme size, for a figure placed on a page k times wider than WIDTH
    (e.g. k = 3: a 900 px panel in a 3000 px page). Call once, after all the traces, annotations and shapes."""
    def axis(a):
        a.update(tickfont_size=12 * k, title_font_size=13 * k, linewidth=1.5 * k, gridwidth=k,
                 ticklabelstandoff=round(6 * k), title_standoff=round(10 * k))
    fig.for_each_xaxis(axis)
    fig.for_each_yaxis(axis)
    fig.update_layout(font_size=13 * k, legend=dict(font_size=12 * k, itemwidth=30 * k))
    if "coloraxis" in fig.layout and fig.layout.coloraxis.colorbar is not None:
        cb = fig.layout.coloraxis.colorbar
        cb.update(tickfont_size=11 * k, thickness=(cb.thickness or 8) * k, title_font_size=12 * k)
    for a in fig.layout.annotations:
        a.font.size = (a.font.size or 13) * k
        a.yshift = (a.yshift or 0) * k
    for s in fig.layout.shapes:
        s.line.width = (s.line.width if s.line.width is not None else 2) * k
    for t in fig.data:
        if t.type == "scatter":
            if t.line is not None:
                t.line.width = (t.line.width if t.line.width is not None else 2) * k
            if t.marker is not None:
                t.marker.size = (t.marker.size if t.marker.size is not None else 8) * k
    return fig


def save(fig: go.Figure, name: str, source: str | Path | None = None,
         formats: Sequence[str] = ("pdf", "png"), scale: float = 3) -> Path:
    """Save to plots/<path of `source` in data/>/<name>.<format>, or plots/<name>.<format> without `source`.

    source: folder in data/ the figure is about (experiment, combo or run); None if it mixes experiments.
    formats: "html" (interactive) is also possible. scale: png pixels per px (3 = 288 dpi).
    Returns the path without extension."""
    folder = PLOTS
    if source is not None:
        source = Path(source)
        folder /= (source if source.is_absolute() else ROOT / source).relative_to(DATA)
    folder.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        path = folder / f"{name}.{fmt}"
        if fmt == "html":
            fig.write_html(path, include_plotlyjs="cdn")
        else:
            fig.write_image(path, scale=scale if fmt == "png" else 1)
            if fmt == "png":        # size on paper: 96 px = 1 inch
                with Image.open(path) as image:
                    image.save(path, dpi=(96 * scale, 96 * scale))
    return folder / name
