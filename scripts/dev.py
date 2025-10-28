import jax
import jax.random as jr
import jax.numpy as jnp
import equinox as eqx
import matplotlib.pyplot as plt

from src.policy import RANDPolicy, make_prms_to_policy_fn
from src.tasks import KheperaxQDTask
from src.qd import SpecializationRepertoire, ContinuousMutation, make_train_fn, default_metrics, compute_cvt_centroids


policy = RANDPolicy(key=jr.key(0))
prms_to_policy = make_prms_to_policy_fn(policy)
fctry = lambda key: eqx.filter(RANDPolicy(key=key), eqx.is_array)

task = KheperaxQDTask(prms_to_policy)

repertoire_cls = SpecializationRepertoire

mutation_fn = ContinuousMutation(0.03, 1.0)

centroids = compute_cvt_centroids(2, 10_000, 1024, 0.0, 1.0, key=jr.key(0))

train_fn = make_train_fn(repertoire_cls, mutation_fn, task, fctry, 4, 2, 2, default_metrics, centroids, return_trace=True)

final_state, trace = train_fn(jr.key(1)); assert trace is not None

plt.plot(trace["coverage"])
plt.show()