"""Coverage of the final niche before each event:
    plots/baseline_short/events_coverage_{warmup,later}.pdf   over time
    plots/baseline_short/coverage_vs_samples.pdf              against the number of samples per individual

    for s in $(seq 0 9); do uv run python -m scripts.figures.event_curves $s; done   # data/baseline_short/events
    uv run python -m scripts.figures.coverage_samples                                 # seed 9, right panel
    uv run python -m scripts.figures.events_coverage
"""
import glob
import json

import numpy as np
from plotly.subplots import make_subplots

from src.figures.theme import DEV, INK, MUT, THIRD, WIDTH, add_band, save

OUT = "data/baseline_short/events"
events = [e for f in sorted(glob.glob(f"{OUT}/curves_seed*.json")) for e in json.load(open(f))]
D, M = r"$\mathbf{d}$", r"$\mathbf{m}$"
T = np.arange(-475, 1, 25)
KS = (1, 2, 4, 8, 16, 32, 64)
EQUAL = 450             # points of the equal-size pooled coverage (event_curves.EQUAL)
OFFSPRING = 8           # offspring per parent per generation (N / nb_centroids)
DASHES = {-400: "dot", -200: "dash", 0: "solid"}


def series(e) -> dict:
    out = {k: np.full(len(T), np.nan) for k in ("pd", "pm", "ed", "em", "own", "md", "mm", "id", "im", "id90", "im90")}
    out.update({f"k{j}_{x}": np.full((len(T), len(KS)), np.nan) for j in ("pooled", "ind") for x in ("dev", "mut")})
    for r in e["rows"]:
        if "cov_k" not in r:
            continue
        i = int(np.searchsorted(T, r["t"] - e["G"]))
        out["pd"][i], out["pm"][i] = r["cov_dev"], r["cov_mut"]
        out["ed"][i], out["em"][i] = r["cov_equal"]["dev"], r["cov_equal"]["mut"]     # EQUAL points, no ceiling
        out["own"][i], out["md"][i], out["mm"][i] = (r["cov_matched"][k] for k in ("own", "dev", "mut"))
        out["id"][i], out["im"][i] = np.mean(r["ind_cov_dev"]), np.mean(r["ind_cov_mut"])        # over individuals
        out["id90"][i], out["im90"][i] = np.percentile(r["ind_cov_dev"], 90), np.percentile(r["ind_cov_mut"], 90)
        for b, k in enumerate(KS):
            for j in ("pooled", "ind"):
                for x in ("dev", "mut"):
                    out[f"k{j}_{x}"][i, b] = r["cov_k"][str(k)][f"{j}_{x}"]
    return out


def over_time(kind: str, matched: bool = True):
    """matched: with the central panel (one point per member). Without it, the pooled panel draws EQUAL points of
    each pooled distribution (event_curves.py; fewer if the cluster is smaller): with all 64 x 64, the coverage of
    d nears 1 early and the curves look parallel afterwards."""
    sel = [series(e) for e in events if e["set"] == kind]
    titles = ("Pooled (64 members × 64 samples)", "Matched (one point per member)", "Individuals (64 samples each)")
    fig = make_subplots(1, 3 if matched else 2, horizontal_spacing=0.07 if matched else 0.16,
                        subplot_titles=titles if matched else (f"Pooled ({EQUAL} points)", titles[2]))
    fig.update_layout(width=WIDTH if matched else 2 * THIRD, height=270, legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.3))
    fig.update_annotations(font_size=11)
    panels = ((1, (("pd", DEV, D), ("pm", MUT, M))),
              (2, (("own", INK, "Members"), ("md", DEV, None), ("mm", MUT, None))),
              (3, (("id", DEV, None), ("im", MUT, None))))
    if not matched:
        panels = ((1, (("ed", DEV, D), ("em", MUT, M))), (2, panels[2][1]))
    for col, keys in panels:
        for k, color, name in keys:
            y = np.array([s[k] for s in sel])
            m, sd = np.nanmean(y, 0), np.nanstd(y, 0)
            add_band(fig, T, m, m - sd, m + sd, color, name, row=1, col=col)
    # individuals: mean (with the band) and 90th percentile (dashed) over the 64 individuals
    for k, color in (("id90", DEV), ("im90", MUT)):
        fig.add_scatter(x=T, y=np.nanmean([s[k] for s in sel], 0), mode="lines", showlegend=False,
                        line=dict(color=color, dash="dash", width=1.5), row=1, col=panels[-1][0])
    for name, dash in (("Mean", "solid"), ("90th pct.", "dash")):
        fig.add_scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color=INK, dash=dash, width=1.5))
    fig.update_xaxes(title_text="Generations before the event")
    fig.update_yaxes(title_text="Coverage of the final niche", col=1)
    save(fig, f"events_coverage_{kind}", "data/baseline_short", ("pdf",))


def against_samples():
    sel = [series(e) for e in events]
    seed9 = np.load(f"{OUT}/cov_k_seed9.npz")
    fig = make_subplots(1, 3, horizontal_spacing=0.08, subplot_titles=(
        f"Pooled over members (all {len(sel)} events)", f"Individuals, median (all {len(sel)} events)",
        "Individuals, median (seed 9, 1 event)"))
    fig.update_layout(width=WIDTH, height=280, legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.32))
    fig.update_annotations(font_size=11)
    for col, j in ((1, "pooled"), (2, "ind")):
        for rel, dash in DASHES.items():
            i = int(np.searchsorted(T, rel))
            for x, color, name in (("dev", DEV, D), ("mut", MUT, M)):
                y = np.nanmean([s[f"k{j}_{x}"][i] for s in sel], 0)
                fig.add_scatter(x=KS, y=y, mode="lines", line=dict(color=color, dash=dash, width=1.8),
                                name=name[:-1] + (rf"\text{{, {-rel} gen. before}}$" if rel else r"\text{, at the event}$"),
                                showlegend=col == 1, legendgroup=f"{x}{rel}", row=1, col=col)
    times, ks, cov = seed9["times"], seed9["ks"], seed9["cov"]
    for rel, dash in DASHES.items():
        i = int(np.flatnonzero(times == 1000 + rel)[0]) if (1000 + rel) in times else 0
        for j, color in ((0, DEV), (1, MUT)):
            fig.add_scatter(x=ks, y=cov[i, :, j], mode="lines", line=dict(color=color, dash=dash, width=1.8),
                            showlegend=False, row=1, col=3)
    for col in (1, 2, 3):
        fig.add_vline(x=OFFSPRING, line=dict(color=INK, width=1, dash="dot"), row=1, col=col)
    fig.update_xaxes(type="log", title_text="Samples per individual", tickvals=KS, ticktext=[str(k) for k in KS])
    fig.update_xaxes(tickvals=[1, 8, 64, 512, 4096], ticktext=["1", "8", "64", "512", "4096"], row=1, col=3)
    fig.update_yaxes(title_text="Coverage of the final niche", col=1)
    save(fig, "coverage_vs_samples", "data/baseline_short", ("pdf",))


if __name__ == "__main__":
    over_time("warmup", matched=False)
    over_time("later")
    against_samples()
    sel = [series(e) for e in events]
    for name, a, b in (("pooled", "pd", "pm"), ("matched", "md", "mm"), ("individuals", "id", "im")):
        lead = np.array([[np.nanmean(s[a][T < -275] - s[b][T < -275]), np.nanmean(s[a][T >= -200] - s[b][T >= -200])]
                         for s in sel])
        print(f"{name}: d - m early {np.mean(lead[:, 0]):+.3f}, late {np.mean(lead[:, 1]):+.3f}; events with d > m: "
              f"early {(lead[:, 0] > 0).sum()}, late {(lead[:, 1] > 0).sum()} of {len(sel)}")
    own = np.array([[np.nanmean(s["own"][T >= -200]), np.nanmean(s["md"][T >= -200]), np.nanmean(s["mm"][T >= -200])]
                    for s in sel])
    print("matched, last 200 gens (mean over events): members %.3f  d %.3f  m %.3f" % tuple(own.mean(0)))
