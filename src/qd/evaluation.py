import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
from .spe_mapelites import compute_specialisation
from .intervention import Intervention
from ..tasks import Task
from .train import TrainState
from .mutation import MutationFunction

from functools import partial

def make_evaluation_fn(cfg, task: Task, mutation_fn: MutationFunction, intervention: Intervention|None):
    """"""
    sample_size = cfg["evaluation"].get("sample_size")
    
    if not sample_size :
        return lambda *args, **kwargs: {}
    
    K = cfg["evaluation"].get("K", cfg["K"])
    
    @partial(jax.vmap, in_axes=(0, 0, None))
    def batched_eval_fn(genotype, key, outer_infos):
        return jax.vmap(task.eval, in_axes=(None,0, None))(genotype, jr.split(key, K), outer_infos)

    @partial(jax.vmap, in_axes=(0, 0, None))
    def batched_eval_mutant_fn(genotype, key, outer_infos):
        keval, kmut = jr.split(key)
        mutant = mutation_fn(genotype, kmut)
        return jax.vmap(task.eval, in_axes=(None,0, None))(mutant, jr.split(keval, K), outer_infos)
    
    def _evaluation_fn(state: TrainState, key: jax.Array):
        
        key_select, key_eval, key_eval_mut = jr.split(key, 3)
        sample = state.repertoire.select(key_select, sample_size)
        
        fitnesses, descriptors, _ = batched_eval_fn(sample.genotypes, jr.split(key_eval, sample_size), state.intervention_prms)
        dev_specialisations = jnp.mean(jax.vmap(partial(compute_specialisation, decay_rate=cfg["repertoire"].get("alpha", 0.1)))(descriptors), axis=-1)

        mut_fitnesses, mut_descriptors, _ = batched_eval_mutant_fn(sample.genotypes, jr.split(key_eval_mut, sample_size), state.intervention_prms)
        mut_specialisations = jnp.mean(jax.vmap(partial(compute_specialisation, decay_rate=cfg["repertoire"].get("alpha", 0.1)))(mut_descriptors), axis=-1)

        avg_descr_dev = jnp.mean(descriptors, axis=1)
        avg_descr_mut = jnp.mean(mut_descriptors, axis=1)
        dists_mut_dev_avg = jnp.linalg.norm(avg_descr_dev-avg_descr_mut, axis=-1) # N,
        

        evaluation_metrics = {
            "dev_specialization (avg)": jnp.mean(dev_specialisations),
            "mut_specialisation (avg)": jnp.mean(mut_specialisations),
            "fitness_dev (avg)": jnp.mean(fitnesses),
            "fitness_mut (avg)": jnp.mean(mut_fitnesses),
            "dist(D, DM (avg)": jnp.mean(dists_mut_dev_avg)
        }

        if intervention is not None:

            pass

        return evaluation_metrics

    return _evaluation_fn