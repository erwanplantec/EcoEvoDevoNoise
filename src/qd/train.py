import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jax.sharding import PartitionSpec, NamedSharding
from flax.struct import PyTreeNode
from typing import Callable
from jaxtyping import Float, PyTree

from .mutation import MutationFunction
from ..policy import Policy
from ..log import Logger
from .mapelites import MapElitesRepertoire

type RNGKey=jax.Array
type Genotype=PyTree
type Repertoire=MapElitesRepertoire

class TrainState(PyTreeNode):
    repertoire: MapElitesRepertoire
    steps: int
    
def extract_parents_data(repertoire):
    data =  {
        "descriptors": repertoire.descriptors,
        "fitnesses": repertoire.fitnesses
    }
    if hasattr(repertoire, "spe_scores"):
        data["spe_scores"] = repertoire.spe_scores
    else:
        data["spe_scores"] = jnp.full_like(repertoire.fitnesses, jnp.nan)
    return data

def make_train_fn(repertoire_cls: type[MapElitesRepertoire], 
                  mutation_fn: MutationFunction, 
                  eval_fn: Callable[[Genotype,RNGKey], tuple[Float,Float,PyTree]], 
                  policy_fctry: Callable[[RNGKey], Policy],
                  N: int,
                  K: int,
                  train_steps: int,
                  centroids: jax.Array,
                  *,
                  metrics_fn: Callable|None=None,
                  evaluation_fn: Callable|None=None,
                  nb_devices: int|None=None,
                  nb_init_genotypes: int|None=None,
                  mutation_fn_is_batched: bool=False,
                  logger: Logger|None=None,
                  ckpt_fn: Callable[[TrainState],None]|None=None,
                  return_trace: bool=False,
                  verbose: bool=False,
                  repertoire_kwargs: dict={}):
    """
    make training function
    """
    if K>0:
        @jax.vmap
        def batched_eval_fn(genotype, key):
            return jax.vmap(eval_fn, in_axes=(None,0))(genotype, jr.split(key, K))
    else:
        @jax.vmap
        def batched_eval_fn(genotype, key):
            return eval_fn(genotype, key)

    nb_devices = nb_devices if nb_devices is not None else jax.device_count()
    assert N%nb_devices==0
    device_mesh = jax.make_mesh((nb_devices,), ("N",))
    partition = PartitionSpec(("N",))
    sharding = NamedSharding(device_mesh, partition)
    batched_eval_fn = jax.jit(
        batched_eval_fn,
        in_shardings=sharding, 
        out_shardings=sharding
    )
    mutation_fn = jax.vmap(mutation_fn) if not mutation_fn_is_batched else mutation_fn
    mutation_fn = jax.jit(mutation_fn, out_shardings=sharding) #type:ignore
    # ---
    @jax.jit
    def _train_step(state: TrainState, key: jax.Array)->tuple[TrainState,dict|None]:
        
        key_sample, key_mut, key_task, key_add, key_eval = jr.split(key, 5)
        repertoire_sample: MapElitesRepertoire = state.repertoire.select(key_sample, N)
        parents_extra_scores = extract_parents_data(repertoire_sample)
        genotypes = mutation_fn(repertoire_sample.genotypes, jr.split(key_mut,N))
        fitnesses, descriptors, task_extra_scores = batched_eval_fn(genotypes, jr.split(key_task,N))
        extra_scores = {
            "parents": parents_extra_scores,
            "task": task_extra_scores
        }
        repertoire, repertoire_infos = state.repertoire.add(genotypes, fitnesses, descriptors, extra_scores, key=key_add)

        state = state.replace(repertoire=repertoire, steps=state.steps+1)

        if metrics_fn is not None:
            metrics = metrics_fn(state, genotypes, fitnesses, descriptors, repertoire_infos)
        else:
            metrics = None

        if evaluation_fn is not None:
            eval_data = evaluation_fn(state, key_eval)
        else:
            eval_data = None
   
        data = {"metrics": metrics, "eval": eval_data}

        if logger is not None:
            logger.log(data)

        if ckpt_fn is not None:
            ckpt_fn(state)

        if verbose:
            jax.debug.print("\n".join([f"{k}: {v}" for k, v in metrics.items()])) #type:ignore

        aux = data if return_trace else None

        return state, aux

    nb_init_genotypes = N if nb_init_genotypes is None else nb_init_genotypes

    def _train(key):

        key_init, key_eval, key_train, key_rep = jr.split(key, 4)
        init_genotypes = jax.vmap(lambda key: eqx.filter(policy_fctry(key), eqx.is_array))(jr.split(key_init, nb_init_genotypes))
        fitnesses, descriptors, task_extra_scores = batched_eval_fn(init_genotypes, jr.split(key_eval, nb_init_genotypes))
        N, K, B = descriptors.shape
        extra_scores = {
            "parents": {
                "descriptors": jnp.full((N, B), jnp.nan),
                "fitnesses": jnp.full((N,), jnp.nan),
                "spe_scores": jnp.full((N,), jnp.nan)
            },
            "task": task_extra_scores
        }

        init_repertoire = repertoire_cls.init(batch_of_genotypes=init_genotypes, 
                                              batch_of_fitnesses=fitnesses, 
                                              batch_of_descriptors=descriptors, 
                                              centroids=centroids, 
                                              batch_of_extra_scores=extra_scores,
                                              key=key_rep,
                                              **repertoire_kwargs)

        init_state = TrainState(repertoire=init_repertoire, steps=0) #type:ignore
        
        results = jax.lax.scan(_train_step, init_state, jr.split(key_train, train_steps))

        return results

    # ---

    return _train
