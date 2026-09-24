import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jax.sharding import PartitionSpec, NamedSharding
from flax.struct import PyTreeNode
from typing import Callable
from jaxtyping import Float, PyTree
from functools import partial

from .mutation import MutationFunction
from .crossover import CrossoverFunction
from .pairing import PairingStrategy, RandomPairing
from .mapelites import MapElitesRepertoire
from ..intervention import Intervention
from ..tasks.core import Task
from ..policy import Policy
from ..log import WandbLogger

type RNGKey=jax.Array
type Genotype=PyTree
type Repertoire=MapElitesRepertoire

class TrainState(PyTreeNode):
    repertoire: MapElitesRepertoire
    steps: int
    key: jax.Array
    intervention_prms: PyTree|None

def make_train_fn(repertoire_cls: type[MapElitesRepertoire],
                  mutation_fn: MutationFunction,
                  task: Task,
                  policy_fctry: Callable[[RNGKey], Policy],
                  N: int,
                  K: int,
                  train_steps: int,
                  centroids: jax.Array,
                  *,
                  crossover_fn: CrossoverFunction|None=None,
                  pairing_fn: PairingStrategy|None=None,
                  metrics_fn: Callable|None=None,
                  intervention_fn: Intervention|None=None,
                  nb_devices: int|None=None,
                  nb_init_genotypes: int|None=None,
                  mutation_fn_is_batched: bool=False,
                  logger: WandbLogger|None=None,
                  ckpt_fn: Callable[[TrainState],None]|None=None,
                  return_trace: bool=False,
                  verbose: bool=False,
                  repertoire_kwargs: dict={}):
    """
    make training function
    """
    _outer_infos_axes = {"intervention": None, "parent_bd": 0}
    if K>0:
        @partial(jax.vmap, in_axes=(0, 0, _outer_infos_axes))
        def batched_eval_fn(genotype, key, infos):
            return jax.vmap(task.eval, in_axes=(None,0,None))(genotype, jr.split(key, K), infos)
    else:
        @partial(jax.vmap, in_axes=(0, 0, _outer_infos_axes))
        def batched_eval_fn(genotype, key, infos):
            return task.eval(genotype, key, infos)


    nb_devices = nb_devices if nb_devices is not None else jax.device_count()
    assert N%nb_devices==0
    device_mesh = jax.make_mesh((nb_devices,), ("N",))
    partition = PartitionSpec(("N",))
    sharding = NamedSharding(device_mesh, partition)
    batched_eval_fn = jax.jit(
        batched_eval_fn,
        in_shardings=(sharding, sharding, {"intervention": None, "parent_bd": sharding}),
        out_shardings=sharding
    )
    mutation_fn = jax.vmap(mutation_fn) if not mutation_fn_is_batched else mutation_fn
    mutation_fn = jax.jit(mutation_fn, out_shardings=sharding) #type:ignore

    # resolve crossover: if provided, build vmapped operator and resolve pairing
    _do_crossover = crossover_fn is not None
    if _do_crossover:
        _pairing_fn = pairing_fn if pairing_fn is not None else RandomPairing()
        batched_crossover_fn = jax.jit(jax.vmap(crossover_fn))
    # ---
    @eqx.filter_jit
    def _train_step(state: TrainState, step: int)->tuple[TrainState,dict|None]:

        if _do_crossover:
            new_key, key_intervention, key_sample, key_pair, key_cross, key_mut, key_task, key_add, key_eval = jr.split(state.key, 9)
        else:
            new_key, key_intervention, key_sample, key_mut, key_task, key_add, key_eval = jr.split(state.key, 7)

        repertoire_sample: MapElitesRepertoire = state.repertoire.select(key_sample, N)
        parents_infos = repertoire_cls.extract_parents_data(repertoire_sample)

        if _do_crossover:
            pool_b_genotypes = _pairing_fn(state.repertoire, repertoire_sample, key_pair)
            crossed_genotypes = batched_crossover_fn(repertoire_sample.genotypes, pool_b_genotypes, jr.split(key_cross, N))
            genotypes = mutation_fn(crossed_genotypes, jr.split(key_mut, N), repertoire_sample.genotype_infos)
        else:
            genotypes = mutation_fn(repertoire_sample.genotypes, jr.split(key_mut,N), repertoire_sample.genotype_infos)
        parent_bd = repertoire_sample.descriptors  # (N, B)
        outer_infos = {"intervention": state.intervention_prms, "parent_bd": parent_bd}
        fitnesses, descriptors, task_extra_scores = batched_eval_fn(genotypes, jr.split(key_task,N), outer_infos)
        repertoire, repertoire_infos = state.repertoire.add(batch_of_genotypes=genotypes, 
                                                            batch_of_fitnesses=fitnesses, 
                                                            batch_of_descriptors=descriptors,
                                                            batch_of_task_extra_scores= task_extra_scores, 
                                                            batch_of_parents_infos=parents_infos,
                                                            key=key_add)

        state = state.replace(repertoire=repertoire, steps=state.steps+1, key=new_key)

        if intervention_fn is not None:
            state = intervention_fn(state, key_intervention)

        if metrics_fn is not None:
            metrics = metrics_fn(state=state, genotypes=genotypes, fitnesses=fitnesses, 
                                 descriptors=descriptors, repertoire_infos=repertoire_infos, 
                                 parents_infos=parents_infos)
        else:
            metrics = None


        if logger is not None:
            logger.log(metrics, state, key_eval)

        if ckpt_fn is not None:
            ckpt_fn(state)

        if verbose:
            jax.debug.print("\n".join([f"{k}: {v}" for k, v in metrics.items()])) #type:ignore

        aux = metrics if return_trace else None

        return state, aux

    nb_init_genotypes = N if nb_init_genotypes is None else nb_init_genotypes

    def _train(key):
        """main training loop"""
        key_init, key_eval, key_train, key_int, key_rep = jr.split(key, 5)
        init_genotypes = jax.vmap(lambda key: eqx.filter(policy_fctry(key), eqx.is_array))(jr.split(key_init, nb_init_genotypes))
        intervention_prms = intervention_fn.init(key_int) if intervention_fn is not None else None
        B = centroids.shape[-1]
        outer_infos_init = {"intervention": intervention_prms, "parent_bd": jnp.zeros((nb_init_genotypes, B))}
        fitnesses, descriptors, task_extra_scores = batched_eval_fn(init_genotypes, jr.split(key_eval, nb_init_genotypes), outer_infos_init)
        N, K, B = descriptors.shape

        init_repertoire = repertoire_cls.init(batch_of_genotypes=init_genotypes, 
                                              batch_of_fitnesses=fitnesses, 
                                              batch_of_descriptors=descriptors, 
                                              batch_of_task_extra_scores=task_extra_scores,
                                              centroids=centroids,
                                              key=key_rep,
                                              **repertoire_kwargs)


        assert isinstance(init_repertoire, repertoire_cls)

        init_state = TrainState(repertoire=init_repertoire, steps=0, key=key_train, intervention_prms=intervention_prms) 
        
        results = jax.lax.scan(_train_step, init_state, jnp.arange(train_steps)) #type:ignore

        return results

    # ---

    return _train
