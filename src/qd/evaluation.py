import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
from jaxtyping import PyTree
from jax.flatten_util import ravel_pytree

from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, get_cells_indices

from .utils import compute_specialisation
from .intervention import Intervention
from ..tasks import Task
from .train import Genotype, TrainState
from .mutation import MutationFunction

from functools import partial

def hausdorff_distance(u: jax.Array, v: jax.Array):
    dists = jnp.linalg.norm(u[:,None]-v[None], axis=-1) # dU,dV
    h_uv = jnp.max(jnp.min(dists, axis=1))
    h_vu = jnp.max(jnp.min(dists, axis=0)) 
    H = jnp.maximum(h_uv, h_vu)
    return H

def knn_diversity(xs: jax.Array, k: int=16):
    dists = jnp.linalg.norm(xs[None]-xs[:,None], axis=-1) # n, n
    min_k, _ = jax.lax.approx_min_k(dists, k)
    return min_k.mean()

def entropy(p: jax.Array):
    """Shannon entropy of a categorical distribution p of shape (nb_classes,)."""
    return -jnp.sum(jnp.where(p > 0, p * jnp.log(p), 0.))

def js_divergence(p: jax.Array, q: jax.Array) -> jax.Array:
    """Jensen-Shannon divergence between two categorical distributions."""
    m = 0.5 * (p + q)
    return entropy(m) - 0.5 * (entropy(p) + entropy(q))


discretizations = [compute_cvt_centroids(2, 10_000, n, 0., 1., key=jr.key(1)) for n in [8, 16, 64, 128, 256]]

def compute_distribution(bs, centroids):
    indices = get_cells_indices(bs, centroids)
    distr = jax.ops.segment_sum(jnp.ones(len(bs)), indices, num_segments=len(centroids))
    distr = distr / len(bs)
    return distr

def describe_distribution(xs: jax.Array, compute_entropy=True):
    metrics = {}
    metrics["mean"] =  xs.mean(axis=0)
    s_scores = compute_specialisation(xs)
    metrics["avg_s_score"] = jnp.mean(s_scores)
    metrics["min_s_score"] = jnp.min(s_scores)
    metrics["max_s_score"] = jnp.max(s_scores)
    if compute_entropy:
        for centroids in discretizations:
            p = compute_distribution(xs, centroids)
            H = entropy(p)
            metrics[f"H_{len(centroids)}"] = H

    return metrics

def eval_developmental_distribution(genotype: Genotype, key: jax.Array, infos: PyTree, k: int, task: Task)->tuple[dict,jax.Array]:
    keys = jr.split(key, k)
    fitnesses, descriptors, task_infos =  jax.vmap(task.eval, in_axes=(None,0,None))(genotype, keys, infos) 
    behavioural_distribution_metrics = describe_distribution(descriptors)
    dimensionwise_description_metrics = {}
    for d, descriptor in enumerate(descriptors.T):
        metrics = describe_distribution(descriptor[:,None], compute_entropy=False)
        dimensionwise_description_metrics = {**dimensionwise_description_metrics, 
                                             **{f"B_{d}:{k}": v for k, v in metrics.items()}}
    if isinstance(task_infos, dict) and task_infos.get("phenotype", None) is not None:
        phenotypes = jax.vmap(lambda tree: ravel_pytree(tree)[0])(task_infos["phenotype"])
        phenotypic_distribution_metrics = describe_distribution(phenotypes, compute_entropy=False)
    else:
        phenotypic_distribution_metrics = {}
    return ({
        "avg_fitness": jnp.mean(fitnesses),
        "min_fitness": jnp.min(fitnesses),
        "max_fitness": jnp.max(fitnesses),
        "var_fitness": jnp.var(fitnesses),
        **{f"B:{k}": v for k, v in behavioural_distribution_metrics.items()},
        **dimensionwise_description_metrics,
        **{f"P: {k}": v for k, v in phenotypic_distribution_metrics.items()}
        }, 
        descriptors
    )

def eval_mutational_distribution(genotype: Genotype, genotype_infos: PyTree, key: jax.Array, infos: PyTree, k: int, task: Task, mutation_fn: MutationFunction)->tuple[dict,jax.Array]:
    key_mutate, key_eval = jr.split(key, 2)
    mutants = jax.vmap(mutation_fn, in_axes=(None, 0, None))(genotype, jr.split(key_mutate, k), genotype_infos)
    fitnesses, descriptors, task_infos =  jax.vmap(task.eval, in_axes=(0,0,None))(mutants, jr.split(key_eval, k), infos)
    behavioural_distribution_metrics = describe_distribution(descriptors)
    dimensionwise_description_metrics = {}
    for d, descriptor in enumerate(descriptors.T):
        metrics = describe_distribution(descriptor[:,None], compute_entropy=False)
        dimensionwise_description_metrics = {**dimensionwise_description_metrics, 
                                             **{f"B_{d}:{k}": v for k, v in metrics.items()}}
    
    if isinstance(task_infos, dict) and task_infos.get("phenotype", None) is not None:
        phenotypes = jax.vmap(lambda tree: ravel_pytree(tree)[0])(task_infos["phenotype"])
        phenotypic_distribution_metrics = describe_distribution(phenotypes, compute_entropy=False)
    else:
        phenotypic_distribution_metrics = {}
    return ({
        "avg_fitness": jnp.mean(fitnesses),
        "min_fitness": jnp.min(fitnesses),
        "max_fitness": jnp.max(fitnesses),
        "var_fitness": jnp.var(fitnesses),
        **{f"B:{k}": v for k, v in behavioural_distribution_metrics.items()},
        **dimensionwise_description_metrics,
        **{f"P:{k}": v for k, v in phenotypic_distribution_metrics.items()}
        },
        descriptors
    )

def reduce_metrics(metrics: dict):
    avg_metrics = {f"{k} (avg)": jnp.mean(v) for k, v in metrics.items()}
    min_metrics = {f"{k} (min)": jnp.min(v) for k, v in metrics.items()}
    max_metrics = {f"{k} (max)": jnp.max(v) for k, v in metrics.items()}
    var_metrics = {f"{k} (var)": jnp.var(v) for k, v in metrics.items()}
    return {**avg_metrics, **min_metrics, **max_metrics, **var_metrics}

def make_evaluation_fn(cfg, task: Task, mutation_fn: MutationFunction, intervention: Intervention|None):
    """"""
    K = cfg["evaluation"].get("K", cfg["K"])

    _outer_infos_axes = {"intervention": None, "parent_bd": 0}
    _eval_developmental = jax.vmap(partial(eval_developmental_distribution, k=K, task=task), in_axes=(0, 0, _outer_infos_axes))
    _eval_mutational = jax.vmap(partial(eval_mutational_distribution, k=K, task=task, mutation_fn=mutation_fn), in_axes=(0, 0, 0, _outer_infos_axes))

    sample_size = cfg["evaluation"].get("sample_size")
    
    if not sample_size :
        return lambda *args, **kwargs: {}
    
    def _evaluation_fn(state: TrainState, key: jax.Array):
        
        key_select, key_eval, key_eval_mut = jr.split(key, 3)
        sample = state.repertoire.select(key_select, sample_size)
        
        outer_infos = {"intervention": state.intervention_prms, "parent_bd": sample.descriptors}
        developmental_metrics, developmental_samples = _eval_developmental(sample.genotypes, jr.split(key_eval, sample_size), outer_infos)
        mutational_metrics, mutational_samples = _eval_mutational(sample.genotypes, sample.genotype_infos, jr.split(key_eval_mut, sample_size), outer_infos)

        H_mutational_developmental = jax.vmap(hausdorff_distance)(developmental_samples, mutational_samples)

        def _js_dm(dev_desc, mut_desc):
            return jnp.stack([
                js_divergence(compute_distribution(dev_desc, c), compute_distribution(mut_desc, c))
                for c in discretizations
            ])

        js_dm = jax.vmap(_js_dm)(developmental_samples, mutational_samples)  # (sample_size, nb_discretizations)

        evaluation_metrics = {
            **{f"DM:{k}": v for k, v in mutational_metrics.items()},
            **{f"D:{k}": v for k, v in developmental_metrics.items()},
            "H_MD": H_mutational_developmental,
            **{f"Djs_dm_{len(discretizations[i])}": js_dm[:, i] for i in range(len(discretizations))},
        }

        return reduce_metrics(evaluation_metrics)

    return _evaluation_fn