import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import matplotlib.pyplot as plt
import _pickle as pickle
import os
import shutil
from tqdm import tqdm
from scipy import stats
from jax.flatten_util import ravel_pytree
from functools import partial
import seaborn as sns
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from celluloid import Camera
from IPython.display import HTML, display
import matplotlib as mpl
from sklearn.preprocessing import StandardScaler
from kheperax.envs.maze_maps import KHEPERAX_MAZES
from qdax.core.containers.mapelites_repertoire import get_cells_indices, compute_cvt_centroids

rdb = r"$r(\mathbf{d}_{\mathcal{B}})$"
rmb = r"$r(\mathbf{m}_{\mathcal{B}})$"

def load_run(run_path: str, samples: int=100_000, history_vars: list[str]|None=None, load_samples: bool=True, load_ckpts: bool=True, seed: int=0):

    import wandb # only for old W&B runs: uv sync --extra legacy
    run = wandb.Api(timeout=60).run(run_path)

    group = run.group
    cfg = run.config

    df = run.history(samples=samples, keys=history_vars)

    has_local_data = os.path.exists(f"data/{group}") or os.path.isfile(f"data/{group}.zip")
    if has_local_data:
        print("run has local data, loading it...")
        if not os.path.exists(f"data/{group}"):
            print(" unzipping archive")
            unzip(group)
            #os.remove(f"data/{group}.zip")
        sample_files = os.listdir(f"data/{group}/{seed}/samples")
        if sample_files and load_samples:
            print(" run has samples, loading ...")
            samples_data = load_data(f"data/{group}/{seed}/samples")
            samples_data = to_numpy(samples_data)
            samples_data = {int(k[:-4].split("-")[-1]): v for k, v in samples_data.items()}
            print(" samples loaded")
        else:
            samples_data = None
        ckpt_files =  os.listdir(f"data/{group}/{seed}/ckpts")
        if ckpt_files and load_ckpts:
            print(" run has ckpts, loading ...")
            ckpts_data = load_data(f"data/{group}/{seed}/ckpts")
            print(" ckpts loaded")
        else:
            ckpts_data = None
        print("local data loaded")
    else:
        samples_data, ckpts_data = None, None

    return cfg, df, samples_data, ckpts_data

def plot_map(map: str, ax, color="k", linewidth=10):
    segments = KHEPERAX_MAZES[map].segments
    for seg in segments:
        ax.plot([seg.p1.x, seg.p2.x], [seg.p1.y, seg.p2.y], color=color, linewidth=linewidth)

def unzip(filename):
    shutil.unpack_archive(f"data/{filename}.zip","data/" )

def load_data(path):
    files = os.listdir(path)
    data = {}
    for file in tqdm(files):
        with open(f"{path}/{file}", "rb") as f:
            data[file] = pickle.load(f)
    return data

def load_group(group, project="ednn_stome"):
    import wandb # only for old W&B runs: uv sync --extra legacy
    api = wandb.Api()
    runs = api.runs(f"erpl/{project}", filters={"group": group}, lazy=False)
    return runs

def to_numpy(tree):
    return jax.tree.map(np.asarray, tree)

def to_jax(tree):
    return jax.tree.map(jnp.asarray, tree)

@jax.jit
def chamfer_distance(A, B):
    dists = jnp.linalg.norm(A[None]-B[:,None], axis=-1)
    distance = jnp.min(dists, axis=1).sum() + jnp.min(dists, axis=0).sum() 
    return distance

@jax.jit
def hausdorff_distance(A, B):
    dists = jnp.linalg.norm(A[None]-B[:,None], axis=-1)
    distance = jnp.maximum(jnp.max(jnp.min(dists, axis=0)), jnp.max(jnp.min(dists, axis=1))) 
    return distance

def x_symmetry(xs, center=None):
    axis = jnp.asarray([-1.0, 1.0])

    if center is None:
        center = jnp.mean(xs, axis=0).at[1].set(0.)

    xs_centered = xs - center[None]
    xs_mirrored = xs_centered * axis[None] 
    return jnp.exp(-chamfer_distance(xs_centered, xs_mirrored))

def y_symmetry(xs, center=None):
    axis = jnp.asarray([1.0, -1.0])

    if center is None:
        center = jnp.mean(xs, axis=0).at[0].set(0.)

    xs_centered = xs - center[None]
    xs_mirrored = xs_centered * axis[None] 
    return jnp.exp(-chamfer_distance(xs_centered, xs_mirrored))


def compute_metrics(train_states, eval_fn, mutation_fn, samples=None):

    def _mut_and_eval(genotype, key):
        k1, k2 = jr.split(key)
        return eval_fn(mutation_fn(genotype, k1), k2, None)

    if samples is None:
        samples = np.arange(len(train_states.step))
    
    nb_smaples, samples_size = train_states.repertoire.fitnesses.shape

    batched_mut_eval = jax.jit(jax.vmap(_mut_and_eval, in_axes=(None,0)))
    batched_eval = jax.jit(jax.vmap(lambda g, k: eval_fn(g, k, None), in_axes=(None,0)))  

    nb_trials = 512

    check_if_viable = lambda b: (b[...,0]>0.1)&(b[...,0]<0.2)
    meval = jax.vmap(batched_mut_eval, in_axes=(0,None))
    deval = jax.vmap(batched_eval, in_axes=(0,None))

    p_dev = np.zeros((len(samples), samples_size))
    p_mut = np.zeros((len(samples), samples_size))
    all_mut_descrs = np.zeros((len(samples), samples_size, nb_trials, 2))
    all_dev_descrs = np.zeros((len(samples), samples_size, nb_trials, 2))
    i=0
    for sample_id in tqdm(samples):
        genotypes = jax.tree.map(lambda x: x[sample_id], train_states.repertoire.genotypes)
        _, mut_descrs, _ = to_numpy(meval(genotypes, jr.split(jr.key(0), nb_trials)))
        _, dev_descrs, _ = to_numpy(deval(genotypes, jr.split(jr.key(0), nb_trials)))

        p_viable_mut = check_if_viable(mut_descrs).mean(-1)
        p_viable_dev = check_if_viable(dev_descrs).mean(-1)

        p_dev[i] = p_viable_dev
        p_mut[i] = p_viable_mut
        all_dev_descrs[i] = dev_descrs
        all_mut_descrs[i] = mut_descrs
        i+=1

def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    KL divergence KL(p || q) for categorical distributions.

    Convention:
    - 0 * log(0 / q) = 0  (p[i]=0 contributes nothing)
    - p[i] > 0, q[i]=0    -> +inf (q has zero mass where p doesn't)

    Args:
        p: probability array of shape (C,), must sum to 1
        q: probability array of shape (C,), must sum to 1

    Returns:
        KL(p || q) in nats (use / np.log(2) for bits)
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    # Only sum over categories where p[i] > 0
    mask = p > 0

    # For those categories, q[i]=0 yields log(0) = -inf -> term is +inf
    with np.errstate(divide="ignore"):  # suppress log(0) warning; handled by mask
        log_ratio = np.log2(p[mask]) - np.log2(q[mask])

    return float(np.sum(p[mask] * log_ratio))

def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Jensen-Shannon divergence JSD(p || q) = 0.5*KL(p||m) + 0.5*KL(q||m)
    where m = (p + q) / 2.

    Unlike KL, JSD is always finite and symmetric. The mixture m[i] = 0
    only when both p[i] = 0 and q[i] = 0, so the problematic q[i]=0
    case from KL never arises.

    Returns a value in [0, log(2)] nats, or [0, 1] bits if divided by log(2).
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    m = 0.5 * (p + q)

    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)

def compute_distribution(bs, centroids):
    indices = get_cells_indices(bs, centroids)
    distr = jax.ops.segment_sum(np.ones(len(bs)), indices, num_segments=len(centroids))
    distr = distr / len(bs)
    return distr
