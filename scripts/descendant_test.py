"""Does less overlap with others pay off? Descendants of sampled individuals vs their variational overlap:
plots/stats/descendants.md

    uv run python -m scripts.descendant_test

data/baseline_long, the generations with 2048-sample evaluations (individual_niche_coverage_dense.py caches). For each
distinct sampled individual i with a species and at least one other sampled member of it (as individual_divergence.py):
    d_con, m_con   median D_JS(d_i, d_j), D_JS(m_i, m_j) to the sampled members j of its species (512 atomic niches)
    m_all          median D_JS(m_i, m_j) to every other sampled individual (any species)
    (D_JS high = little overlap)
    fitness        its fitness (sample record)
Outcome: descendants of i alive at G + H (H in HORIZONS): occupants at G + H whose ancestry (first parent, genealogy
record) goes back to i. Within each seed and generation: Spearman correlation of the outcome with each measure, and the
partial one controlling for fitness (ranks, residuals of a linear fit on the fitness rank). Per seed: mean over the
generations of a group; test over the 10 seeds: Wilcoxon signed-rank (two-sided) of the mean correlations.
Less overlap pays off -> positive correlation between divergence and descendants.

Fitness is the energy spent to reach the niche, so it mostly reflects where the individual is: relative fitness =
fitness - median fitness of the occupants of the same niche in the population records within +- REL_WINDOW generations
(every 500), the part that decides who wins a niche. Partial correlations control for relative fitness.
Within species (WITHIN): species with at least MIN_MEMBERS sampled members at a generation; measures, log(1 + descendants)
and relative fitness centred on the species mean; per seed, Spearman of the centred values pooled over its species and
the group's generations; Wilcoxon over the seeds.
Figure plots/baseline_long/descendants_overlap: centred overlap vs centred log(1 + descendants at +PLOT_H), one panel per
measure and stage, least-squares line.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

from scripts.figures.individual_niche_coverage_dense import evaluate, evaluator
from scripts.figures.pair_divergence import SOURCE, histogram
from scripts.figures.species_interactions import js
from src.experiment import load_run
from src.log import read_records

GROUPS = {"expansion": (1000, 2000, 5000), "late": (20_000, 90_000, 95_000)}     # G + H within the run
HORIZONS = (10, 50, 100)        # few individuals have descendants after ~100 generations (max age 5)
MEASURES = ("d_con", "m_con", "m_all", "fitness", "relfit")
REL_WINDOW, MIN_MEMBERS, PLOT_H = 2500, 3, 10


def descendants(gen_rec, G, niches, H):
    """Number of occupants at G + H descending from each occupant of `niches` at G."""
    lab = np.full(gen_rec["occupied"].shape[1], -1)
    lab[niches] = np.arange(len(niches))
    for g in range(G + 1, G + H + 1):
        par, occ = gen_rec["parent"][g], gen_rec["occupied"][g]
        lab = np.where(par >= 0, lab[np.maximum(par, 0)], lab)
        lab = np.where(occ, lab, -1)
    return np.bincount(lab[lab >= 0], minlength=len(niches))


def partial(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return np.corrcoef(res(rx), res(ry))[0, 1]


def seed_rows(seed):
    run_dir = Path(f"{SOURCE}/seed_{seed}")
    f = np.load(run_dir / "species_interactions.npz")
    run = load_run(run_dir)
    hist, ev = histogram(np.asarray(run.load_checkpoint().repertoire.centroids)), evaluator(run)
    gen_rec = read_records(run_dir / "genealogy")
    pop = read_records(run_dir / "population")
    out = []
    for G in sorted({g for v in GROUPS.values() for g in v}):
        t = int(np.flatnonzero(f["gens"] == G)[0])
        dev, mut = evaluate(run, G, ev)
        fit = np.asarray(run.load_sample(G).repertoire.fitnesses)
        lab, niche = f["sample_labels"][t], f["sample_niches"][t]
        _, first = np.unique(niche, return_index=True)
        ind = [i for i in first if lab[i] >= 0]
        ind = [i for i in ind if any(lab[j] == lab[i] for j in ind if j != i)]
        allind = list(first)
        hd, hm = {i: hist(dev[i]) for i in allind}, {i: hist(mut[i]) for i in allind}
        assert gen_rec["occupied"][G][niche[ind]].all()
        row = dict(seed=seed, G=G, fitness=fit[ind], lab=lab[ind])
        near = np.abs(pop["gens"] - G) <= REL_WINDOW
        pf = np.where(pop["occupied"][near], pop["fitnesses"][near], np.nan)          # records, niches
        row["relfit"] = fit[ind] - np.nanmedian(pf[:, niche[ind]], 0)
        row["d_con"] = np.array([np.median([js(hd[i], hd[j]) for j in ind if j != i and lab[j] == lab[i]]) for i in ind])
        row["m_con"] = np.array([np.median([js(hm[i], hm[j]) for j in ind if j != i and lab[j] == lab[i]]) for i in ind])
        row["m_all"] = np.array([np.median([js(hm[i], hm[j]) for j in allind if j != i]) for i in ind])
        for H in HORIZONS:
            row[f"desc_{H}"] = descendants(gen_rec, G, niche[ind], H)
        out.append(row)
        print(f"seed {seed}, G {G}: {len(ind)} individuals", flush=True)
    return out


def main():
    rows = [r for s in range(10) for r in seed_rows(s)]
    lines = ["# Descendants vs overlap (data/baseline_long)", "",
             "Spearman correlation with the number of descendants at G + H; mean over seeds of the per-seed mean over "
             "the group's generations; Wilcoxon p over the 10 seeds. Partial: controlling for relative fitness (within niche).", "",
             "| group | H | measure | rho | positive seeds | p | partial rho | positive | p |", "|---|---|---|---|---|---|---|---|---|"]
    for gname, gens in GROUPS.items():
        for H in HORIZONS:
            for m in MEASURES:
                per, per_p = [], []
                for s in range(10):
                    rs = [r for r in rows if r["seed"] == s and r["G"] in gens and len(r[m]) >= 5]
                    c = [spearmanr(r[m], r[f"desc_{H}"]).correlation for r in rs]
                    cp = [partial(r[m], r[f"desc_{H}"], r["relfit"]) if m not in ("fitness", "relfit") else np.nan
                          for r in rs]
                    per.append(np.nanmean(c)); per_p.append(np.nanmean(cp))
                per, per_p = np.array(per), np.array(per_p)
                ok = np.isfinite(per)
                txt = f"| {gname} | +{H} | {m} | {per[ok].mean():.2f} ± {per[ok].std(ddof=1):.2f} | {np.sum(per[ok] > 0)}/{ok.sum()} | {wilcoxon(per[ok]).pvalue:.2g} |"
                okp = np.isfinite(per_p)
                txt += (f" {per_p[okp].mean():.2f} ± {per_p[okp].std(ddof=1):.2f} | {np.sum(per_p[okp] > 0)}/{okp.sum()} | "
                        f"{wilcoxon(per_p[okp]).pvalue:.2g} |" if okp.sum() > 1 else " | | |")
                lines.append(txt)
    n = sum(len(r["fitness"]) for r in rows)
    lines.append(f"\n{n} individual-generations; share with no descendant: " + ", ".join(
        f"+{H}: {np.mean(np.concatenate([r[f'desc_{H}'] for r in rows]) == 0):.0%}" for H in HORIZONS))
    lines.append("Correlations between the measures (Spearman, all individual-generations pooled): " + ", ".join(
        f"{a}-{b} {spearmanr(np.concatenate([r[a] for r in rows]), np.concatenate([r[b] for r in rows])).correlation:.2f}"
        for a, b in combinations(MEASURES, 2)))
    lines += within(rows)
    print("\n".join(lines))
    plot(rows)
    plot_2d(rows)
    Path("plots/stats").mkdir(parents=True, exist_ok=True)
    Path("plots/stats/descendants.md").write_text("\n".join(lines) + "\n")


def centred(rows, gens, key, H=None):
    """Per seed: values centred on their species' mean (species with >= MIN_MEMBERS members), pooled."""
    out = {}
    for r in rows:
        if r["G"] not in gens:
            continue
        v = np.log1p(r[f"desc_{H}"]) if key == "desc" else r[key]
        for sp in np.unique(r["lab"]):
            k = r["lab"] == sp
            if k.sum() >= MIN_MEMBERS:
                out.setdefault(r["seed"], []).append(v[k] - v[k].mean())
    return {s: np.concatenate(v) for s, v in out.items()}


def within(rows):
    lines = ["", f"## Within species (>= {MIN_MEMBERS} sampled members; values centred on the species mean)", "",
             "| group | H | measure | individuals | rho | positive seeds | p | partial rho (relative fitness) | positive | p |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for gname, gens in GROUPS.items():
        for H in HORIZONS:
            y = centred(rows, gens, "desc", H)
            z = centred(rows, gens, "relfit")
            for m in ("d_con", "m_con", "m_all", "relfit"):
                x = centred(rows, gens, m)
                seeds = [s for s in x if len(x[s]) >= 6 and np.ptp(y[s]) > 0]
                c = np.array([spearmanr(x[s], y[s]).correlation for s in seeds])
                txt = (f"| {gname} | +{H} | {m} | {sum(len(x[s]) for s in seeds)} | {np.nanmean(c):.2f} ± {np.nanstd(c, ddof=1):.2f}"
                       f" | {np.sum(c > 0)}/{len(c)} | {wilcoxon(c[np.isfinite(c)]).pvalue:.2g} |")
                if m != "relfit":
                    cp = np.array([partial(x[s], y[s], z[s]) for s in seeds])
                    txt += f" {np.nanmean(cp):.2f} ± {np.nanstd(cp, ddof=1):.2f} | {np.sum(cp > 0)}/{len(cp)} | {wilcoxon(cp[np.isfinite(cp)]).pvalue:.2g} |"
                else:
                    txt += " | | |"
                lines.append(txt)
    return lines


def plot(rows):
    from plotly.subplots import make_subplots
    from scipy.stats import linregress
    from src.figures.theme import CATEGORICAL, WIDTH, MUTED, save
    names = {"d_con": "<b>d</b> divergence to conspecifics", "m_con": "<b>m</b> divergence to conspecifics",
             "m_all": "<b>m</b> divergence to all others"}
    fig = make_subplots(len(GROUPS), 3, shared_yaxes=True, horizontal_spacing=0.05, vertical_spacing=0.16,
                        subplot_titles=[f"{g.capitalize()}: {names[m]}" for g in GROUPS for m in names])
    fig.update_layout(width=WIDTH, height=440, showlegend=False, margin=dict(l=55, r=10, t=30, b=45))
    fig.update_annotations(font_size=10)
    rng = np.random.default_rng(0)
    for r_, (gname, gens) in enumerate(GROUPS.items()):
        y = centred(rows, gens, "desc", PLOT_H)
        for c_, m in enumerate(names):
            x = centred(rows, gens, m)
            xs, ys = np.concatenate([x[s] for s in x]), np.concatenate([y[s] for s in x])
            color = CATEGORICAL[r_]
            fig.add_scatter(x=xs, y=ys + rng.uniform(-0.02, 0.02, len(ys)), mode="markers", row=r_ + 1, col=c_ + 1,
                            marker=dict(size=3, color=color, opacity=0.4))
            f = linregress(xs, ys)
            lx = np.array([xs.min(), xs.max()])
            fig.add_scatter(x=lx, y=f.intercept + f.slope * lx, mode="lines", line=dict(color=INK_LINE, width=2),
                            row=r_ + 1, col=c_ + 1)
            fig.add_annotation(text=f"slope {f.slope:.2f}, r = {f.rvalue:.2f}, n = {len(xs)}", x=0.02, y=0.98,
                               xref=f"x{r_ * 3 + c_ + 1 if r_ * 3 + c_ else ''} domain",
                               yref=f"y{r_ * 3 + c_ + 1 if r_ * 3 + c_ else ''} domain", xanchor="left", yanchor="top",
                               showarrow=False, font=dict(size=9, color=MUTED))
    fig.update_yaxes(title_text=f"log(1 + descendants at +{PLOT_H}),<br>centred on species", col=1)
    fig.add_annotation(text="Divergence D<sub>JS</sub> (bits), centred on the species mean", x=0.5, y=0, xref="paper",
                       yref="paper", yshift=-38, showarrow=False, font=dict(size=11, color=MUTED))
    save(fig, "descendants_overlap", SOURCE)


INK_LINE = "#191919"


def plot_2d(rows, H=PLOT_H):
    """Descendants against developmental (x) and mutational (y) divergence to conspecifics: one point per individual
    (species with >= MIN_MEMBERS sampled members), colour and size = descendants at +H (grey: none)."""
    from plotly.subplots import make_subplots
    from src.figures.theme import HALF, MUTED, SEQUENTIAL, WIDTH, save
    fig = make_subplots(1, len(GROUPS), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[g.capitalize() + " (generations " + ", ".join(f"{x:,}".replace(",", " ") for x in v) + ")"
                                        for g, v in GROUPS.items()])
    fig.update_layout(width=WIDTH, height=HALF, showlegend=False, margin=dict(l=55, r=10, t=30, b=50))
    fig.update_annotations(font_size=11)
    top = max(np.log1p(r[f"desc_{H}"]).max() for r in rows)
    for c, (gname, gens) in enumerate(GROUPS.items()):
        x, y, n = [], [], []
        for r in rows:
            if r["G"] not in gens:
                continue
            for sp in np.unique(r["lab"]):
                k = r["lab"] == sp
                if k.sum() >= MIN_MEMBERS:
                    x += list(r["d_con"][k]); y += list(r["m_con"][k]); n += list(r[f"desc_{H}"][k])
        x, y, n = map(np.array, (x, y, n))
        z = n == 0
        fig.add_scatter(x=x[z], y=y[z], mode="markers", marker=dict(size=3, color="#c8c8c8"), row=1, col=c + 1)
        o = np.argsort(n[~z])
        fig.add_scatter(x=x[~z][o], y=y[~z][o], mode="markers", row=1, col=c + 1,
                        marker=dict(size=3 + 2.5 * np.log1p(n[~z][o]), color=np.log1p(n[~z][o]), cmin=0, cmax=top,
                                    colorscale=SEQUENTIAL, line=dict(width=0), opacity=0.85,
                                    showscale=c == len(GROUPS) - 1,
                                    colorbar=dict(title=f"Descendants<br>at +{H}", thickness=10, len=0.8,
                                                  tickvals=np.log1p([1, 3, 10, 30]), ticktext=["1", "3", "10", "30"])))
        print(f"{gname}: {len(n)} individuals, {np.mean(z):.0%} without descendants at +{H}")
    fig.update_xaxes(range=[0, 1.02], dtick=0.25)
    fig.update_yaxes(range=[0, 1.02], dtick=0.25)
    fig.update_yaxes(title_text="Median D<sub>JS</sub>(<b>m</b><sub>i</sub>, <b>m</b><sub>j</sub>)<br>to conspecifics", col=1)
    fig.add_annotation(text="Median D<sub>JS</sub>(<b>d</b><sub>i</sub>, <b>d</b><sub>j</sub>) to conspecifics (bits)",
                       x=0.5, y=0, xref="paper", yref="paper", yshift=-40, showarrow=False, font=dict(size=11, color=MUTED))
    save(fig, "descendants_dev_mut", SOURCE)


if __name__ == "__main__":
    main()
