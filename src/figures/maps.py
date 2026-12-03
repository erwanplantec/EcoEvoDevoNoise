"""Fitness of a repertoire on the CVT partition of a Kheperax maze (plotly)."""
import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from src.figures.theme import EMPTY, INK, MUTED, SEQUENTIAL, SURFACE, figure
from src.plot import get_voronoi_finite_polygons_2d


def fitness_map(fitnesses, centroids, geometry: dict, vmin: float, vmax: float = 0.0, size: int = 194,
                colorbar: bool = True) -> go.Figure:
    """Square map of `size` px, without title (the top margin aligns it with the other 250 px panels). Fitnesses below `vmin` get its color (the colorbar then says "≤").

    fitnesses: one per niche, -inf if empty.
    geometry: `walls` [x1, y1, x2, y2] and `start`, in descriptor space (webui.explorer.task_geometry)."""
    fitnesses = np.asarray(fitnesses).ravel()
    regions, vertices = get_voronoi_finite_polygons_2d(np.asarray(centroids))
    left, right, top, bottom = 12, 70 if colorbar else 12, 44, 12
    fig = figure(width=left + size + right, height=top + size + bottom, showlegend=False,
                 margin=dict(l=left, r=right, t=top, b=bottom))

    for region, f in zip(regions, fitnesses):
        x, y = vertices[region].T
        color = EMPTY if f == -np.inf else sample_colorscale(
            SEQUENTIAL, [float(np.clip((f - vmin) / (vmax - vmin), 0, 1))])[0]
        fig.add_scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=color, line=dict(color=SURFACE, width=0.5),
                        hoverinfo="skip")
    for x1, y1, x2, y2 in geometry["walls"]:
        fig.add_scatter(x=[x1, x2], y=[y1, y2], mode="lines", line=dict(color=INK, width=2), cliponaxis=False)
    fig.add_scatter(x=geometry["start"][:1], y=geometry["start"][1:], mode="markers",
                    marker=dict(size=8, color=SURFACE, line=dict(color=INK, width=2)))

    if colorbar:
        ticks = np.linspace(vmin, vmax, 3)
        text = [f"{t:g}".replace("-", "−") for t in ticks]
        if fitnesses[fitnesses > -np.inf].min() < vmin:
            text[0] = "≤ " + text[0]
        fig.add_scatter(x=[None], y=[None], mode="markers", marker=dict(
            color=[vmin], cmin=vmin, cmax=vmax, colorscale=SEQUENTIAL, showscale=True,
            colorbar=dict(title=dict(text="Fitness", font=dict(size=12, color=MUTED)), thickness=8, len=0.75, x=1.03,
                          xpad=0, outlinewidth=0, tickvals=ticks, ticktext=text, tickfont=dict(size=11, color=MUTED))))
    axis = dict(range=[0, 1], visible=False, automargin=False)
    return fig.update_layout(xaxis=axis, yaxis=axis)
