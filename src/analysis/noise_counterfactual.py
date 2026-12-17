"""Counterfactual distributions: how the behaviour distributions of evolved genotypes change when the developmental
noise and the mutation strength are changed. Computed by scripts/counterfactual.py, read with `load`.

For one genotype g, a developmental noise s_d and a mutation strength s_m: `n_evals` mutants of g (strength s_m)
each developed once (noise s_d), their descriptors binned on the 128 CVT cells of src/qd/evaluation.py (as the
`evaluation` metrics of the training log). With s_m = 0 the mutants are g itself: the developmental distribution
D(s_d); with s_m > 0, the mutational distribution M(s_d, s_m).

s_d and s_m are given as factors of the values of the run (s_d0: `policy.sigma`, or `sigma_epigenetic`, or the
genotype's own value if it is evolved; s_m0: `mutation.sigma_mut`), the originals are D0 = D(s_d0), M0 = M(s_d0, s_m0).
All the (s_d, s_m) of a genotype use the same random numbers (common random numbers: latent draws and mutation
directions are only rescaled), so differences between them are not sampling noise of independent draws.

Both values are traced arguments of a single jitted function: the whole grid is computed without recompiling.
"""
import copy
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from qdax.core.containers.mapelites_repertoire import get_cells_indices

from src.qd.evaluation import discretizations

CENTROIDS = discretizations[0]          # 128 CVT cells
FOLDER = "counterfactual"               # <run>/counterfactual/gen-<G>.npz, settings.yaml


def noise_field(policy) -> str:
    """Name of the developmental noise attribute of the policy."""
    for name in ("sigma_epigenetic", "sigma"):
        if hasattr(policy, name):
            return name
    raise ValueError(f"{type(policy).__name__} has no developmental noise attribute (sigma / sigma_epigenetic).")


def original_values(config: dict, policy, genotypes) -> tuple[np.ndarray, float]:
    """s_d0 of each genotype (batched, leading axis) and s_m0."""
    if config["mutation"]["which"] != "continuous":
        raise NotImplementedError(f"mutation '{config['mutation']['which']}': only 'continuous' has a fixed "
                                  "sigma_mut to change.")
    field = noise_field(policy)
    n = len(jax.tree.leaves(genotypes)[0])
    own = getattr(genotypes, field, None)            # evolved noise (sigma_is_parameter): in the genotype
    sd0 = np.full(n, float(getattr(policy, field))) if own is None else np.asarray(own, float).reshape(n)
    return sd0, float(config["mutation"]["sigma_mut"])


def make_kernel(experiment, mutation_fn, n_evals: int):
    """jitted (genotypes (B, ...), s_d (B,), s_m (B,), keys (B,), parent descriptors (B, 2)) -> counts (B, 128).
    Compiled once per batch size B."""
    task, policy = experiment.task, experiment.policy
    field = noise_field(policy)
    _, statics = eqx.partition(policy, eqx.is_array)

    def one(genotype, sd, sm, key, parent_bd):
        task_cf = copy.copy(task)                    # same task, policy with the noise s_d (traced)
        task_cf.prms_to_policy = lambda prms: eqx.tree_at(lambda p: getattr(p, field), eqx.combine(prms, statics),
                                                          sd, is_leaf=lambda x: x is None)
        mutate = eqx.tree_at(lambda m: m.sigma_mut, mutation_fn, sm)
        key_mut, key_eval = jr.split(key)
        mutants = jax.vmap(mutate, in_axes=(None, 0, None))(genotype, jr.split(key_mut, n_evals), None)
        infos = {"parent_bd": parent_bd}
        _, descriptors, _ = jax.vmap(task_cf.eval, in_axes=(0, 0, None))(mutants, jr.split(key_eval, n_evals), infos)
        cells = get_cells_indices(descriptors, CENTROIDS)
        return jax.ops.segment_sum(jnp.ones(n_evals, jnp.int32), cells, num_segments=len(CENTROIDS))

    return jax.jit(jax.vmap(one))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def entropy_bits(counts: np.ndarray) -> np.ndarray:
    """Entropy (bits) of the histograms on the last axis."""
    p = counts / counts.sum(-1, keepdims=True)
    return -np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0), -1)


def js_bits(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence (bits, in [0, 1]) between histograms (last axis, broadcast)."""
    p, q = a / a.sum(-1, keepdims=True), b / b.sum(-1, keepdims=True)
    return entropy_bits((p + q) / 2) - (entropy_bits(p) + entropy_bits(q)) / 2


def metrics(counts: np.ndarray, dev_factors, mut_factors, orig_dev: float = 1.0) -> dict[str, np.ndarray]:
    """counts (..., n_dev, n_mut, 128), factors of the grid (1 and mut 0 must be in it). orig_dev: dev factor of
    the originals D0 / M0 (0 for runs computed with a --dev-ref of scripts/counterfactual.py: no noise of their own).
    Arrays (..., n_dev, n_mut):
        H        entropy of the distribution (bits): D(s_d) in column s_m = 0, M(s_d, s_m) elsewhere
        dH       H - H of the original of the same kind (D0 for s_m = 0, M0 elsewhere)
        JS_orig  JS divergence to that original
        JS_M0    JS divergence to M0 (the original mutational distribution), for all the distributions
        JS_dm    JS divergence between M(s_d, s_m) and D(s_d) (0 in column s_m = 0)"""
    dev_factors, mut_factors = list(dev_factors), list(mut_factors)
    d0, m0, z = dev_factors.index(orig_dev), mut_factors.index(1.0), mut_factors.index(0.0)
    dev = counts[..., z:z + 1, :]                                    # D(s_d), (..., n_dev, 1, 128)
    orig = np.where(np.arange(len(mut_factors))[:, None] == z,       # D0 or M0, (..., 1, n_mut, 128)
                    counts[..., d0:d0 + 1, z:z + 1, :], counts[..., d0:d0 + 1, m0:m0 + 1, :])
    H = entropy_bits(counts)
    m0 = counts[..., d0:d0 + 1, m0:m0 + 1, :]
    return {"H": H, "dH": H - entropy_bits(orig), "JS_orig": js_bits(counts, orig), "JS_M0": js_bits(counts, m0),
            "JS_dm": js_bits(counts, dev)}


def load(run_dir: str | Path):
    """Long DataFrame of a run: one row per (generation, genotype, s_d, s_m), columns gen, niche, fitness,
    desc_x, desc_y (descriptor of the genotype), dev_factor, mut_factor, sigma_dev, sigma_mut, kind ('dev' / 'mut'), and the metrics of `metrics`.
    Runs computed with a dev_ref (settings.yaml): dev factors are of that absolute reference, originals at factor 0."""
    import pandas as pd
    import yaml
    folder = Path(run_dir) / FOLDER
    settings = yaml.safe_load((folder / "settings.yaml").read_text())
    dev_f, mut_f = np.array(settings["dev_factors"]), np.array(settings["mut_factors"])
    frames = []
    for path in sorted(folder.glob("gen-*.npz"), key=lambda p: int(p.stem[4:])):
        with np.load(path) as f:
            m = metrics(f["counts"], dev_f, mut_f, 0.0 if "dev_ref" in settings else 1.0)
            g, d, s = np.meshgrid(np.arange(len(f["niches"])), np.arange(len(dev_f)), np.arange(len(mut_f)),
                                  indexing="ij")
            frames.append(pd.DataFrame({
                "gen": int(f["gen"]), "niche": f["niches"][g].ravel(), "fitness": f["fitnesses"][g].ravel(),
                "dev_factor": dev_f[d].ravel(), "mut_factor": mut_f[s].ravel(),
                "sigma_dev": (f["sigma_dev0"][g] * dev_f[d]).ravel(), "sigma_mut": (f["sigma_mut0"] * mut_f[s]).ravel(),
                "kind": np.where(mut_f[s] == 0, "dev", "mut").ravel(),
                "desc_x": f["descriptors"][g, 0].ravel(), "desc_y": f["descriptors"][g, 1].ravel(),
                **{k: v.ravel() for k, v in m.items()}}))
    return pd.concat(frames, ignore_index=True)
