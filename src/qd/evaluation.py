import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
from jaxtyping import PyTree
from jax.flatten_util import ravel_pytree

from .spe_mapelites import compute_specialisation
from .intervention import Intervention
from ..tasks import Task
from .train import Genotype, TrainState
from .mutation import MutationFunction

from functools import partial

def knn_diversity(xs: jax.Array, k: int=16):
    dists = jnp.linalg.norm(xs[None]-xs[:,None], axis=-1) # n, n
    min_k, _ = jax.lax.approx_min_k(dists, k)
    return min_k.mean()

def describe_distribution(xs: jax.Array):
    mean = xs.mean(axis=0)
    s_scores = compute_specialisation(xs)
    # dimensionality
    n, d = xs.shape
    k = min(n, d)
    S = jnp.linalg.svd(xs-mean, full_matrices=False, compute_uv=False)
    explained_var = (S**2) / (k - 1)
    total_var = explained_var.sum()
    explained_var_ratio = explained_var / total_var
    # estimate dimensionality by taking 
    dimensionality_metric = jnp.sum(jnp.linspace(0, 1, k) * explained_var_ratio)

    return {
        "avg_s_score": jnp.mean(s_scores),
        "mean": mean, 
        "var": total_var, 
        "knn_diversity": knn_diversity(xs), 
        "dimensionality": dimensionality_metric
    }

def eval_developmental_distribution(genotype: Genotype, key: jax.Array, infos: PyTree, k: int, task: Task)->dict:
    keys = jr.split(key, k)
    fitnesses, descriptors, task_infos =  jax.vmap(task.eval, in_axes=(None,0,None))(genotype, keys, infos) 
    behavioural_distribution_metrics = describe_distribution(descriptors)
    if isinstance(task_infos, dict) and task_infos.get("phenotype", None) is not None:
        phenotypes = jax.vmap(lambda tree: ravel_pytree(tree)[0])(task_infos["phenotype"])
        phenotypic_distribution_metrics = describe_distribution(phenotypes)
    else:
        phenotypic_distribution_metrics = {}
    return {
        "avg_fitness": jnp.mean(fitnesses),
        "min_fitness": jnp.min(fitnesses),
        "max_fitness": jnp.max(fitnesses),
        "var_fitness": jnp.var(fitnesses),
        **{f"B:{k}": v for k, v in behavioural_distribution_metrics.items()},
        **{f"P: {k}": v for k, v in phenotypic_distribution_metrics.items()}
    }

def eval_mutational_distribution(genotype: Genotype, key: jax.Array, infos: PyTree, k: int, task: Task, mutation_fn: MutationFunction)->dict:
    key_mutate, key_eval = jr.split(key, 2)
    mutants = jax.vmap(mutation_fn, in_axes=(None, 0))(genotype, jr.split(key_mutate, k))
    fitnesses, descriptors, task_infos =  jax.vmap(task.eval, in_axes=(0,0,None))(mutants, jr.split(key_eval, k), infos)
    behavioural_distribution_metrics = describe_distribution(descriptors)
    if isinstance(task_infos, dict) and task_infos.get("phenotype", None) is not None:
        phenotypes = jax.vmap(lambda tree: ravel_pytree(tree)[0])(task_infos["phenotype"])
        phenotypic_distribution_metrics = describe_distribution(phenotypes)
    else:
        phenotypic_distribution_metrics = {}
    return {
        "avg_fitness": jnp.mean(fitnesses),
        "min_fitness": jnp.min(fitnesses),
        "max_fitness": jnp.max(fitnesses),
        "var_fitness": jnp.var(fitnesses),
        **{f"B:{k}": v for k, v in behavioural_distribution_metrics.items()},
        **{f"P:{k}": v for k, v in phenotypic_distribution_metrics.items()}
    }

def reduce_metrics(metrics: dict):
    avg_metrics = {f"{k} (avg)": jnp.mean(v) for k, v in metrics.items()}
    min_metrics = {f"{k} (min)": jnp.min(v) for k, v in metrics.items()}
    max_metrics = {f"{k} (max)": jnp.max(v) for k, v in metrics.items()}
    var_metrics = {f"{k} (var)": jnp.var(v) for k, v in metrics.items()}
    return {**avg_metrics, **min_metrics, **max_metrics, **var_metrics}

def make_evaluation_fn(cfg, task: Task, mutation_fn: MutationFunction, intervention: Intervention|None):
    """"""
    K = cfg["evaluation"].get("K", cfg["K"])

    _eval_developmental = jax.vmap(partial(eval_developmental_distribution, k=K, task=task), in_axes=(0, 0, None))
    _eval_mutational = jax.vmap(partial(eval_mutational_distribution, k=K, task=task, mutation_fn=mutation_fn), in_axes=(0, 0, None))

    sample_size = cfg["evaluation"].get("sample_size")
    
    if not sample_size :
        return lambda *args, **kwargs: {}
    
    def _evaluation_fn(state: TrainState, key: jax.Array):
        
        key_select, key_eval, key_eval_mut = jr.split(key, 3)
        sample = state.repertoire.select(key_select, sample_size)
        
        developmental_metrics = _eval_developmental(sample.genotypes, jr.split(key_eval, sample_size), None)
        mutational_metrics = _eval_mutational(sample.genotypes, jr.split(key_eval_mut, sample_size), None)

        evaluation_metrics = {
            **{f"DM:{k}": v for k, v in mutational_metrics.items()},
            **{f"D:{k}": v for k, v in developmental_metrics.items()}
        }

        return reduce_metrics(evaluation_metrics)

    return _evaluation_fn