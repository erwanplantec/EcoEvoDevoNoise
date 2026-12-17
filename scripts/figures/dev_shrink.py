"""Shrinking developmental distribution, maintained mutational distribution: two individuals of baseline_long, one early
(~2k generations), one late (~100k), with similar mutational distributions but a much narrower developmental one.

    uv run python -m scripts.figures.dev_shrink candidates [--seeds 0 ...]       # evaluate the candidates (cached)
    uv run python -m scripts.figures.dev_shrink pairs [--top 20]                # best pairs, printed

Candidates (from <run>/sample_entropies.npz, scripts/sample_entropies.py; individual = (birth generation, niche)):
    early   born in EARLY, H(d) >= EARLY_MIN_HD bits (broad developmental distribution)
    late    born at or after LATE_FROM, H(d) <= LATE_MAX_HD and H(m) >= LATE_MIN_HM bits
Each is evaluated again with N_EVALS developments and N_EVALS mutants (mutation of the run, each developed once, as
the mutational distribution of src/qd/evaluation.py); the descriptors are cached in <run>/CACHE (keys (birth, niche),
dev / mut (n, N_EVALS, 2)).
Pairs (early, late) of the same seed, scored on the 128 CVT cells: JS(M_early, M_late) (similar mutational
distributions: low) and H(D_early) - H(D_late) (shrinking: high).

    uv run python -m scripts.figures.dev_shrink figure [--early 5,2998,253] [--late 5,99496,320] [--n 2048]

Figure (plots/baseline_long/dev_shrink): the developmental and mutational distributions of the two individuals
(seed, birth generation, niche) on the maze, N_DENSE developments / mutants each (cached in
<run>/dev_shrink_<birth>_<niche>.npz). 2 x 2: rows developmental (top) / mutational (bottom), columns early (left) /
late (right); descriptors pooled on a BIN grid, marker size grows with the log of the number of points (so that the
concentration of a narrow distribution shows); entropy (128 CVT cells) above each maze. Size WIDTH_2X2 x
HEIGHT_2X2, lines and text as the PANEL figures of variation_channelling.py.
"""
import argparse

import numpy as np

from scripts.figures.counterfactual_matrices import beyond_corridor
from src.analysis.noise_counterfactual import CENTROIDS, entropy_bits, js_bits
from src.figures.theme import DATA

EXP = "baseline_long"
EARLY = (1000, 3000)
EARLY_MIN_HD = 2.0
LATE_FROM = 90_000
LATE_MAX_HD = 1.0
LATE_MIN_HM = 3.0
N_EVALS = 128
BATCH = 64
CACHE = "dev_shrink.npz"


def candidates(f) -> np.ndarray:
    """Indices (in sample_entropies.npz) of the early and late candidates."""
    b, hd, hm = f["birth"], f["H_dev"], f["H_mut"]
    early = (b >= EARLY[0]) & (b <= EARLY[1]) & (hd >= EARLY_MIN_HD)
    late = (b >= LATE_FROM) & (hd <= LATE_MAX_HD) & (hm >= LATE_MIN_HM)
    return np.flatnonzero(early | late)


def evaluate(run_dir):
    """Developmental and mutational descriptors of the candidates of one run, cached."""
    import jax
    import jax.random as jr
    from src.experiment import load_run, make_algo

    path = run_dir / CACHE
    with np.load(run_dir / "sample_entropies.npz") as f:
        idx = candidates(f)
        birth, niche, sample_gen, sample_ind = f["birth"], f["niche"], f["sample_gen"], f["sample_individual"]
    keys = [(int(birth[i]), int(niche[i])) for i in idx]
    if path.exists():
        with np.load(path) as f:
            if {tuple(k) for k in f["keys"]} >= set(keys) and f["dev"].shape[1] == N_EVALS:
                return
    run = load_run(run_dir)
    task = run.experiment.task
    _, mutation_fn, _ = make_algo(run.config)

    def one(genotype, key, parent_bd):
        k_dev, k_mut, k_eval = jr.split(key, 3)
        infos = {"parent_bd": parent_bd}
        _, dev, _ = jax.vmap(task.eval, (None, 0, None))(genotype, jr.split(k_dev, N_EVALS), infos)
        mutants = jax.vmap(mutation_fn, (None, 0, None))(genotype, jr.split(k_mut, N_EVALS), None)
        _, mut, _ = jax.vmap(task.eval, (0, 0, None))(mutants, jr.split(k_eval, N_EVALS), infos)
        return dev, mut

    fn = jax.jit(jax.vmap(one))
    first = {}                                     # individual -> first generation it is sampled at
    for g, i in zip(sample_gen, sample_ind):
        first.setdefault(int(i), int(g))
    genotypes, descriptors = [], []
    by_gen = {}
    for j, i in enumerate(idx):
        by_gen.setdefault(first[int(i)], []).append(j)
    order = []
    for g in sorted(by_gen):
        r = run.load_sample(g).repertoire
        for j in by_gen[g]:
            row = int(np.flatnonzero(np.asarray(r.niche_ids) == keys[j][1])[0])
            genotypes.append(jax.tree.map(lambda x: x[row], r.genotypes))
            descriptors.append(np.asarray(r.descriptors[row]))
            order.append(j)
    dev, mut = [], []
    for s in range(0, len(order), BATCH):
        n = len(order[s:s + BATCH])
        pad = lambda xs: xs + [xs[-1]] * (BATCH - n)
        g = jax.tree.map(lambda *x: np.stack(x), *pad(genotypes[s:s + BATCH]))
        bd = np.stack(pad(descriptors[s:s + BATCH]))
        ks = jax.vmap(lambda i: jr.fold_in(jr.key(7), i))(np.array(pad(order[s:s + BATCH])))
        d, m = (np.asarray(x)[:n] for x in fn(g, ks, bd))
        dev.append(d), mut.append(m)
        print(f"{run_dir.name}: {s + n} / {len(order)}", flush=True)
    keys = np.array([keys[j] for j in order])
    np.savez_compressed(path, keys=keys, dev=np.concatenate(dev).astype(np.float32),
                        mut=np.concatenate(mut).astype(np.float32))


N_DENSE = 2048
BIN = 0.005             # descriptors pooled on this grid
MARKER = (4.5, 1.8)     # marker size (px) of a point alone, increase per doubling of the number of points
EARLY_PICK = (7, 2000, 48)      # seed, birth, niche: pair 8 of the pairs reaching past the corridor
LATE_PICK = (3, 93497, 253)
WIDTH_2X2, HEIGHT_2X2 = 600, 660
MARGIN_2X2 = dict(l=48, r=6, t=80, b=6)
GAP_2X2 = 44                    # px between the rows (room for the entropy of the bottom row)
TEXT_2X2 = dict(header=32, entropy=28)      # px, as the PANEL figures (variation_channelling.py)


def dense(seed: int, birth: int, niche: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Developmental and mutational descriptors (n, 2) of one individual, cached."""
    run_dir = DATA / EXP / f"seed_{seed}"
    path = run_dir / f"dev_shrink_{birth}_{niche}.npz"
    if path.exists():
        with np.load(path) as f:
            if len(f["dev"]) == n:
                return f["dev"], f["mut"]
    import jax
    import jax.random as jr
    from src.experiment import load_run, make_algo

    with np.load(run_dir / "sample_entropies.npz") as f:
        j = int(np.flatnonzero((f["birth"] == birth) & (f["niche"] == niche))[0])
        gen = int(f["sample_gen"][np.flatnonzero(f["sample_individual"] == j)[0]])
    run = load_run(run_dir)
    r = run.load_sample(gen).repertoire
    row = int(np.flatnonzero(np.asarray(r.niche_ids) == niche)[0])
    genotype = jax.tree.map(lambda x: x[row], r.genotypes)
    task = run.experiment.task
    _, mutation_fn, _ = make_algo(run.config)
    infos = {"parent_bd": np.asarray(r.descriptors[row])}
    chunk = 512

    @jax.jit
    def one(key):
        k_dev, k_mut, k_eval = jr.split(key, 3)
        _, dev, _ = jax.vmap(task.eval, (None, 0, None))(genotype, jr.split(k_dev, chunk), infos)
        mutants = jax.vmap(mutation_fn, (None, 0, None))(genotype, jr.split(k_mut, chunk), None)
        _, mut, _ = jax.vmap(task.eval, (0, 0, None))(mutants, jr.split(k_eval, chunk), infos)
        return dev, mut

    out = [tuple(np.asarray(x) for x in one(jr.fold_in(jr.key(11), c))) for c in range(n // chunk)]
    dev, mut = (np.concatenate(x) for x in zip(*out))
    np.savez_compressed(path, dev=dev, mut=mut)
    return dev, mut


def figure(early, late, n: int, name: str = "dev_shrink"):
    """2 x 2 mazes: rows developmental / mutational, columns early / late."""
    from plotly.subplots import make_subplots
    from scripts.figures.fig4 import draw_maze
    from scripts.figures.variation_channelling import PANEL_SCALE
    from src.experiment import load_run
    from src.figures.theme import DEV, INK, MUT, MUTED, enlarge, rgba, save
    from webui.explorer import task_geometry

    geometry = task_geometry(load_run(DATA / EXP / f"seed_{early[0]}").experiment.task)
    m = MARGIN_2X2
    gap = GAP_2X2 / (HEIGHT_2X2 - m["t"] - m["b"])
    fig = make_subplots(2, 2, horizontal_spacing=0.04, vertical_spacing=gap)
    headers = []
    for c, (who, (seed, birth, niche)) in enumerate((("early", early), ("late", late))):
        dev, mut = dense(seed, birth, niche, n)
        headers.append(f"Generation {birth / 1000:.0f}k")
        for r, (kind, xy, color) in enumerate((("Developmental", dev, DEV), ("Mutational", mut, MUT))):
            h = entropy_bits(counts(xy))
            print(f"{who} seed {seed} ({birth}, {niche}) {kind}: H = {h:.2f} bits")
            k = 2 * r + c + 1
            axes = ("x" if k == 1 else f"x{k}", "y" if k == 1 else f"y{k}")
            pos, count = np.unique(np.round(xy / BIN) * BIN, axis=0, return_counts=True)
            order = np.argsort(count)                               # big markers on top
            fig.add_scatter(x=pos[order, 0], y=pos[order, 1], mode="markers", xaxis=axes[0], yaxis=axes[1],
                            hoverinfo="skip", marker=dict(size=(MARKER[0] + MARKER[1] * np.log2(count[order])) / PANEL_SCALE,
                                                          color=rgba(color, 0.6), line_width=0))
            draw_maze(fig, geometry, axes, width=0.6, start=3)
            fig.add_annotation(text=f"<i>H</i> = {h:.1f} bits", xref=f"{axes[0]} domain", yref=f"{axes[1]} domain",
                               x=0.5, y=1, xanchor="center", yanchor="bottom", showarrow=False)
    fig.update_xaxes(range=[0, 1], showticklabels=False, showline=False, showgrid=False)
    fig.update_yaxes(range=[0, 1], showticklabels=False, showline=False, showgrid=False, scaleanchor="x")
    fig.update_layout(width=WIDTH_2X2, height=HEIGHT_2X2, showlegend=False, margin=m | dict(autoexpand=False))
    enlarge(fig, PANEL_SCALE)       # lines and markers as the other panels of the figure; text set below
    fig.update_annotations(font=dict(size=TEXT_2X2["entropy"], color=MUTED), yshift=2)
    for c, text in enumerate(headers):                                  # columns: generation, above everything
        fig.add_annotation(text=text, xref="x domain" if c == 0 else "x2 domain", yref="paper", x=0.5, y=1,
                           xanchor="center", yanchor="bottom", yshift=TEXT_2X2["entropy"] + 8, showarrow=False,
                           font=dict(size=TEXT_2X2["header"], color=INK))
    for r, label in enumerate(("Developmental", "Mutational")):         # rows: distribution, left
        fig.add_annotation(text=label, xref="paper", yref="y domain" if r == 0 else "y3 domain", x=0, y=0.5,
                           xanchor="right", yanchor="middle", xshift=-8, textangle=-90, showarrow=False,
                           font=dict(size=TEXT_2X2["header"], color=INK))
    save(fig, name, f"data/{EXP}")


def counts(xy: np.ndarray) -> np.ndarray:
    """(..., n, 2) descriptors -> (..., 128) counts on the CVT cells."""
    d = ((xy[..., None, :] - np.asarray(CENTROIDS)) ** 2).sum(-1)
    cells = d.argmin(-1)
    return (cells[..., None] == np.arange(len(CENTROIDS))).sum(-2)


def load(seed: int) -> dict:
    run_dir = DATA / EXP / f"seed_{seed}"
    with np.load(run_dir / CACHE) as f:
        d = dict(f)
    d["birth"] = d["keys"][:, 0]
    d["cdev"], d["cmut"] = counts(d["dev"]), counts(d["mut"])
    d["H_dev"], d["H_mut"] = entropy_bits(d["cdev"]), entropy_bits(d["cmut"])
    return d


def pairs(seeds, top: int):
    rows = []
    for s in seeds:
        d = load(s)
        early = np.flatnonzero(d["birth"] <= EARLY[1])
        late = np.flatnonzero(d["birth"] >= LATE_FROM)
        js = js_bits(d["cmut"][early][:, None], d["cmut"][late][None])        # (early, late)
        drop = d["H_dev"][early][:, None] - d["H_dev"][late][None]
        for a, b in zip(*np.nonzero(np.ones_like(js, bool))):
            e, l = early[a], late[b]
            rows.append((s, *d["keys"][e], *d["keys"][l], js[a, b], drop[a, b], d["H_dev"][e], d["H_dev"][l],
                         d["H_mut"][e], d["H_mut"][l],
                         beyond_corridor(*d["mut"][e].T).mean(), beyond_corridor(*d["mut"][l].T).mean(),
                         d["mut"][e][:, 1].mean(), d["mut"][l][:, 1].mean()))
    rows = np.array(rows, dtype=float)
    rows = rows[rows[:, 5] < 0.25]                                               # similar mutational distributions
    rows = rows[np.argsort(-rows[:, 6])][:top]
    print("seed early(birth,niche) late(birth,niche)  JS_m  dH_d  H_d e->l   H_m e->l   beyond e/l   mean y e/l")
    for r in rows:
        print(f"{int(r[0])}  ({int(r[1])},{int(r[2])})  ({int(r[3])},{int(r[4])})  {r[5]:.2f}  {r[6]:.2f}  "
              f"{r[7]:.2f}->{r[8]:.2f}  {r[9]:.2f}->{r[10]:.2f}  {r[11]:.2f}/{r[12]:.2f}  {r[13]:.2f}/{r[14]:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["candidates", "pairs", "figure"])
    p.add_argument("--early", default=",".join(map(str, EARLY_PICK)), help="seed,birth,niche")
    p.add_argument("--late", default=",".join(map(str, LATE_PICK)), help="seed,birth,niche")
    p.add_argument("--n", type=int, default=N_DENSE, help="developments / mutants (multiple of 512)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()
    if args.what == "candidates":
        for s in args.seeds:
            evaluate(DATA / EXP / f"seed_{s}")
    elif args.what == "pairs":
        pairs(args.seeds, args.top)
    else:
        figure(tuple(map(int, args.early.split(","))), tuple(map(int, args.late.split(","))), args.n)
