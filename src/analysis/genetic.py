import pickle
from pathlib import Path
from dataclasses import dataclass, field

import jax
import numpy as np
from jax.flatten_util import ravel_pytree
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from scipy.optimize import linear_sum_assignment


def _flat_genotypes(genotypes) -> np.ndarray:
    """Flatten a pytree of genotypes to a (N, G) float32 array."""
    return np.asarray(jax.vmap(lambda g: ravel_pytree(g)[0])(genotypes), dtype=np.float32)


def genetic_analysis(
    samples_genotypes: dict[int, np.ndarray],
    out_dir: Path,
    n_components: int = 16,
) -> dict:
    """
    Compute genetic PCA across all time-steps of sampled genotypes.

    Parameters
    ----------
    samples_genotypes : dict mapping step -> pytree of genotypes (N_i, ...)
    out_dir           : directory where pca.pkl will be saved
    n_components      : number of principal components to keep (default 16)

    Returns
    -------
    dict:
        "steps"           : sorted list of step keys
        "flat_genotypes"  : dict step -> (N_i, G) flat array
        "pcs"             : dict step -> (N_i, n_components) projected array
        "pca"             : fitted sklearn PCA object (trained on all steps pooled)
        "explained_variance_ratio" : (n_components,)
    """
    steps = sorted(samples_genotypes.keys())

    # flatten per step
    flat = {step: _flat_genotypes(samples_genotypes[step]) for step in steps}

    # pool all steps to fit PCA
    all_flat = np.concatenate([flat[step] for step in steps], axis=0)
    n_comp = min(n_components, all_flat.shape[0], all_flat.shape[1])
    pca = PCA(n_components=n_comp)
    pcs = pca.fit_transform(all_flat)

    # save PCA object
    pca_path = out_dir / "pca.pkl"
    with open(pca_path, "wb") as f:
        pickle.dump(pca, f)
    print(f"  PCA saved to {pca_path}")

    return {
        "steps":                    steps,
        "pcs":                      pcs,
        "pca":                      pca,
        "explained_variance_ratio": pca.explained_variance_ratio_,
    }
