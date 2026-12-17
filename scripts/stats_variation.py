"""Numbers and tests of the decoupling and GA / niche-density paragraphs of "Evolution of Variation":
plots/stats/variation.md (also printed).

    uv run python -m scripts.stats_variation

Every value is computed here from the runs in data/; nothing is typed in by hand.

H(d), H(m): `d:B:H_128 (avg)` / `m:B:H_128 (avg)` of metrics.jsonl (entropy of the developmental / mutational
distribution over the 128-cell evaluation partition, mean over the 32 sampled genotypes; every 10 generations; natural log in the log, converted to bits here).
Per run, the value "at G" is the mean over the evaluations of the WINDOW generations up to G (G - WINDOW < step <= G);
"initial" is the first evaluation of the run (step 10: the evaluation is not computed at step 0). Peak: the largest windowed value after the opening (steps
> WARMUP), and the generation where it is reached. Values over seeds: mean ± s.d. [min, max] (n).
Decoupling, per run: ΔH(d) = H(d) at FINAL - peak H(d); ΔH(m) = H(m) at FINAL - H(m) at the generation of the H(d)
peak; decoupled seeds: H(d) went down by more than DROP bits while H(m) did not (ΔH(m) > -DROP).
Niche density (data/centroid_density, + data/baseline as 512 centroids: same config): linear regression of H at FINAL
on log2(number of centroids), one point per run (scipy.stats.linregress; slope in bits per doubling).
GA vs MAP-Elites: two-sided Mann-Whitney U test at FINAL.
"""
from pathlib import Path

import numpy as np
from scipy.stats import linregress, mannwhitneyu

from src.log import read_metrics

DATA = Path("data")
OUT = Path("plots/stats/variation.md")
FINAL = 15_000
WARMUP = 500
WINDOW = 500
DROP = 0.2                      # bits
D, M = "d:B:H_128 (avg)", "m:B:H_128 (avg)"

DECOUPLING = {                  # label -> condition folder
    "baseline (standard maze, hypernetwork)": "baseline",
    "baseline_long (100k generations)": "baseline_long",
    "maze empty": "maps/map=empty",
    "maze snake": "maps/map=snake",
    "maze pointmaze": "maps/map=pointmaze",
    "fitness flat": "fitness/fitness=flat",
    "fitness target": "fitness/fitness=target",
    "fitness rand_normal": "fitness/fitness=rand_normal",
    "fitness rand_lognormal": "fitness/fitness=rand_lognormal",
    "neuron hypernetwork, sigma 0.05": "neuron_hypernetwork/sigma=0.05",
    "neuron hypernetwork, sigma 0.1": "neuron_hypernetwork/sigma=0.1",
    "direct encoding, sigma 0.01": "direct/sigma_epigenetic=0.01",
    "direct encoding, sigma 0.05": "direct/sigma_epigenetic=0.05",
    "direct encoding, sigma 0.1": "direct/sigma_epigenetic=0.1",
}
DENSITY = {128: "centroid_density/nb_centroids=128", 256: "centroid_density/nb_centroids=256", 512: "baseline",
           1024: "centroid_density/nb_centroids=1024", 2048: "centroid_density/nb_centroids=2048",
           4096: "centroid_density/nb_centroids=4096"}
NOISE = {s: f"epigenetic_noise/sigma={s}" for s in ("0.0", "0.001", "0.01", "0.05", "0.1", "0.5")}

lines: list[str] = []


def out(s: str = ""):
    print(s)
    lines.append(s)


def fmt(x, digits: int = 2) -> str:
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if not len(x):
        return "n/a"
    f = f".{digits}f"
    return f"{x.mean():{f}} ± {x.std(ddof=1) if len(x) > 1 else 0:{f}} [{x.min():{f}}, {x.max():{f}}] (n = {len(x)})"


def curves(run: Path):
    rows = [r for r in read_metrics(run) if D in r and r[D] is not None]
    step = np.array([r["step"] for r in rows])
    nats = np.log(2)            # metrics.jsonl: natural log; converted to bits as in the figures
    return step, np.array([r[D] for r in rows]) / nats, np.array([r[M] for r in rows]) / nats


def at(step, h, g):
    if g == 0:
        sel = step == step.min()
    else:
        sel = (step > g - WINDOW) & (step <= g)
    return h[sel].mean() if sel.any() and step.max() >= g else np.nan


def runs(cond: str) -> list[Path]:
    return sorted(p for p in (DATA / cond).glob("seed_*") if (p / "metrics.jsonl").exists())


def stats(cond: str, final: int = FINAL) -> dict[str, np.ndarray]:
    res = {k: [] for k in ("d0", "m0", "dpeak", "gpeak", "mpeak", "dfin", "mfin")}
    for run in runs(cond):
        step, d, m = curves(run)
        if step.max() < final:
            continue
        grid = np.arange(WARMUP + WINDOW, final + 1, 100)
        dw = np.array([at(step, d, g) for g in grid])
        i = int(np.nanargmax(dw))
        res["d0"].append(at(step, d, 0)); res["m0"].append(at(step, m, 0))
        res["dpeak"].append(dw[i]); res["gpeak"].append(grid[i]); res["mpeak"].append(at(step, m, grid[i]))
        res["dfin"].append(at(step, d, final)); res["mfin"].append(at(step, m, final))
    return {k: np.array(v) for k, v in res.items()}


# --- decoupling ------------------------------------------------------------------------------------------------------
out("## Decoupling: H(d) and H(m) from the peak of H(d) to the end")
out(f"window {WINDOW} generations; end = {FINAL} (100000 for baseline_long); seeds counted as decoupled: H(d) down by "
    f"more than {DROP} bits, H(m) not (ΔH(m) > -{DROP})")
for label, cond in DECOUPLING.items():
    final = 100_000 if cond == "baseline_long" else FINAL
    s = stats(cond, final)
    n_all = len(runs(cond))
    out(f"\n### {label} ({cond}; {len(s['dfin'])}/{n_all} runs reached {final})")
    if not len(s["dfin"]):
        continue
    dd, dm = s["dfin"] - s["dpeak"], s["mfin"] - s["mpeak"]
    out(f"- peak H(d): {fmt(s['dpeak'])}, at generation {fmt(s['gpeak'], 0)}")
    out(f"- H(d) at {final}: {fmt(s['dfin'])}; ΔH(d): {fmt(dd)}")
    out(f"- H(m) at the H(d) peak: {fmt(s['mpeak'])}; at {final}: {fmt(s['mfin'])}; ΔH(m): {fmt(dm)}")
    out(f"- H(m) - H(d) at {final}: {fmt(s['mfin'] - s['dfin'])}")
    out(f"- decoupled seeds: {int(np.sum((dd < -DROP) & (dm > -DROP)))}/{len(dd)}")
    if cond == "baseline_long":
        for g in (15_000, 50_000):
            s2 = stats(cond, g)
            out(f"- at {g}: H(d) {fmt(s2['dfin'])}, H(m) {fmt(s2['mfin'])}")

# --- GA ----------------------------------------------------------------------------------------------------------------
out("\n## Genetic algorithm (data/ga) vs MAP-Elites (data/baseline)")
ga, me = stats("ga"), stats("baseline")
for name, s in (("GA", ga), ("MAP-Elites", me)):
    out(f"- {name}: initial H(d) {fmt(s['d0'])}, H(m) {fmt(s['m0'])}; at {FINAL}: H(d) {fmt(s['dfin'])}, "
        f"H(m) {fmt(s['mfin'])}")
    out(f"  - change from initial: H(d) {fmt(s['dfin'] - s['d0'])}, H(m) {fmt(s['mfin'] - s['m0'])}")
for name, cond in (("GA", "ga"), ("MAP-Elites", "baseline")):   # maximum over the whole run (warmup included)
    for col, h in (("H(d)", 1), ("H(m)", 2)):
        mx, gm = [], []
        for run in runs(cond):
            c = curves(run)
            grid = np.arange(WINDOW, FINAL + 1, 100)
            w = np.array([at(c[0], c[h], g) for g in grid])
            mx.append(np.nanmax(w)); gm.append(grid[np.nanargmax(w)])
        out(f"- {name}: maximum {col} over the run {fmt(mx)}, at generation {fmt(gm, 0)}")
for k, name in (("dfin", "H(d)"), ("mfin", "H(m)")):
    t = mannwhitneyu(ga[k], me[k])
    out(f"- {name} at {FINAL}, GA vs MAP-Elites: U = {t.statistic:.0f}, p = {t.pvalue:.2g}")

# --- niche density -----------------------------------------------------------------------------------------------------
out("\n## Niche density (data/centroid_density; 512 = data/baseline)")
x, yd, ym = [], [], []
for n, cond in DENSITY.items():
    s = stats(cond)
    out(f"- {n} centroids: H(d) at {FINAL} {fmt(s['dfin'])}; H(m) {fmt(s['mfin'])}; peak H(d) {fmt(s['dpeak'])}")
    x += [np.log2(n)] * len(s["dfin"]); yd += list(s["dfin"]); ym += list(s["mfin"])
for name, y in (("H(d)", yd), ("H(m)", ym)):
    r = linregress(x, y)
    out(f"- regression of {name} at {FINAL} on log2(centroids): slope {r.slope:.3f} ± {r.stderr:.3f} bits per doubling, "
        f"intercept {r.intercept:.2f}, R² = {r.rvalue ** 2:.2f}, p = {r.pvalue:.2g} (n = {len(y)})")

# --- developmental noise ---------------------------------------------------------------------------------------------
out("\n## Developmental noise sigma_D (data/epigenetic_noise; 0.05 = baseline settings)")
fins = {}
for sig, cond in NOISE.items():
    s = stats(cond)
    fins[sig] = s["dfin"]
    out(f"- sigma {sig}: H(d) at {FINAL} {fmt(s['dfin'])}; peak {fmt(s['dpeak'])}; H(m) {fmt(s['mfin'])}")
for a, b in (("0.01", "0.05"), ("0.05", "0.1"), ("0.1", "0.5"), ("0.05", "0.5")):
    t = mannwhitneyu(fins[a], fins[b])
    out(f"- H(d) at {FINAL}, sigma {a} vs {b}: U = {t.statistic:.0f}, p = {t.pvalue:.2g}")

# --- counterfactuals --------------------------------------------------------------------------------------------------
out("\n## Counterfactuals (data/baseline_long, scripts/counterfactual.py; Figure var_evo C)")
out("per generation: mean over the sampled genotypes of a seed, then mean ± s.d. over the seeds; bits. D0 / M0: original "
    "developmental / mutational distributions (noise factor 1, mutation factor 0 / 1); M(s_d = 0): mutants developed "
    "without noise (common random numbers)")
from src.analysis.noise_counterfactual import load            # noqa: E402
cf = []
for run in runs("baseline_long"):
    df = load(run)
    df["seed"] = run.name
    cf.append(df)
import pandas as pd                                          # noqa: E402
cf = pd.concat(cf)


def cell(dev: float, mut: float, col: str) -> dict[int, np.ndarray]:
    x = cf[np.isclose(cf.dev_factor, dev) & np.isclose(cf.mut_factor, mut)]
    per_seed = x.groupby(["gen", "seed"])[col].mean()
    return {g: per_seed.loc[g].to_numpy() for g in sorted(x.gen.unique())}


for name, args in (("H(D0)", (1, 0, "H")), ("H(M0)", (1, 1, "H")), ("JS(D0, M0)", (1, 0, "JS_M0")),
                   ("H(M(s_d = 0))", (0, 1, "H")), ("H(M(s_d = 0)) - H(M0)", (0, 1, "dH")),
                   ("JS(M(s_d = 0), M0)", (0, 1, "JS_M0"))):
    for g, v in cell(*args).items():
        out(f"- {name} at {g}: {fmt(v)}")

# --- channelling -------------------------------------------------------------------------------------------------------
out("\n## Channelling (variation_channelling.npz of scripts/figures/variation_channelling.py; Figure var_evo D)")
out("H: entropy (bits) of the shares of the variance of the 1024 weights of W, developmental / mutational, mean over the "
    "sampled individuals of a generation (2^H: effective number of weights); cos: cosine similarity of the "
    "developmental and mutational share vectors of an individual, mean over individuals; mean ± s.d. over seeds")


def channelling(cond: str, gens) -> None:
    files = [r / "variation_channelling.npz" for r in runs(cond) if (r / "variation_channelling.npz").exists()]
    out(f"### {cond} ({len(files)} runs)")
    if not files:
        return
    data = [np.load(f) for f in files]
    for g in gens:
        rows = [(f["H_dev"][i].mean(), f["H_mut"][i].mean(),
                 np.mean([a @ b / np.linalg.norm(a) / np.linalg.norm(b) for a, b in zip(f["P_dev"][i], f["P_mut"][i])]))
                for f in data for i in np.flatnonzero(f["gens"] == g)]
        if rows:
            hd, hm, c = map(np.array, zip(*rows))
            out(f"- {g}: H dev {fmt(hd)}, H mut {fmt(hm)}, cos {fmt(c)}")


channelling("baseline_long", (0, 500, 1000, 2000, 5000, 15_000, 50_000, 100_000))
channelling("warmup/warmup=500", (500,))
channelling("warmup/warmup=4000", (500, 4000))


def h_mut_at(cond: str, g: int) -> np.ndarray:
    return np.array([np.load(r / "variation_channelling.npz")["H_mut"][list(np.load(r / "variation_channelling.npz")["gens"]).index(g)].mean()
                     for r in runs(cond) if (r / "variation_channelling.npz").exists()])


if len(h_mut_at("warmup/warmup=500", 500)) and len(h_mut_at("warmup/warmup=4000", 4000)):
    t = mannwhitneyu(h_mut_at("warmup/warmup=500", 500), h_mut_at("warmup/warmup=4000", 4000))
    out(f"- H mut at the opening, warmup 500 (gen 500) vs 4000 (gen 4000): Mann-Whitney U = {t.statistic:.0f}, p = {t.pvalue:.2g}")

out("\n## Final coverage by warmup length and encoding (scripts/figures/warmup_direct_coverage.py)")
from scripts.figures.conditions import final_coverage   # noqa: E402
cov = {(e, w): final_coverage(f"{e}/warmup={w}") for e in ("warmup", "direct_warmup") for w in (500, 1000, 2000, 4000)}
for (e, w), v in cov.items():
    out(f"- {'indirect' if e == 'warmup' else 'direct'}, warmup {w}: {fmt(v, 3)}")
for e in ("warmup", "direct_warmup"):
    for w in (2000, 4000):
        out(f"- {e}: warmup 500 vs {w}: Mann-Whitney p = {mannwhitneyu(cov[(e, 500)], cov[(e, w)]).pvalue:.2g}")
for w in (500, 1000, 2000, 4000):
    out(f"- warmup {w}: indirect vs direct p = {mannwhitneyu(cov[('warmup', w)], cov[('direct_warmup', w)]).pvalue:.2g}")

# --- annealing --------------------------------------------------------------------------------------------------------
out("\n## Annealing (data/annealing; Figure annealing)")
out(f"values at G: mean over the {WINDOW} generations up to G (coverage, genetic diversity `avg_genetic_distance`: every "
    "10 generations; H in bits: every 50); mean ± s.d. over seeds")
COLS = {"coverage": ("coverage", 1), "genetic diversity": ("avg_genetic_distance", 1), "H(d)": (D, np.log(2)),
        "H(m)": (M, np.log(2))}


def annealing(cond: str, g: int) -> dict[str, np.ndarray]:
    res = {k: [] for k in COLS}
    for run in runs(cond):
        rows = read_metrics(run)
        for k, (col, scale) in COLS.items():
            v = [r[col] for r in rows if col in r and r[col] is not None and g - WINDOW < r["step"] <= g]
            res[k].append(np.mean(v) / scale if v else np.nan)
    return {k: np.array(v) for k, v in res.items()}


for decay in ("0.0", "1e-05"):
    for sig in ("0.05", "0.0"):
        cond = f"annealing/decay={decay}_sigma={sig}"
        for g in (5000, 10_000, 15_000, 50_000, 100_000):
            v = annealing(cond, g)
            out(f"- decay {decay}, sigma {sig}, at {g}: " + "; ".join(f"{k} {fmt(x)}" for k, x in v.items()))
out("### generation 100000, every decay")
for decay in ("0.0", "1e-06", "5e-06", "1e-05", "5e-05", "0.0001"):
    for sig in ("0.05", "0.0"):
        v = annealing(f"annealing/decay={decay}_sigma={sig}", 100_000)
        out(f"- decay {decay}, sigma {sig}: " + "; ".join(f"{k} {fmt(x)}" for k, x in v.items()))
for decay in ("1e-06", "5e-06", "1e-05", "5e-05", "0.0001"):
    a0 = annealing(f"annealing/decay={decay}_sigma=0.0", 100_000)["coverage"]
    a5 = annealing(f"annealing/decay={decay}_sigma=0.05", 100_000)["coverage"]
    out(f"- decay {decay}: coverage at 100000, sigma 0.05 vs 0: Mann-Whitney p = {mannwhitneyu(a5, a0).pvalue:.2g}")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n")
print(f"\n-> {OUT}")
