import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np


def build_cf_components(
    components: dict,
    n_values: int = 32,
    min_val: float = 1e-3,
    n_samples: int = 128,
) -> dict:
    """
    Pre-build all counterfactual (sigma_dev x sigma_mut) eval functions and store
    them in components["cf"]. Call once before the seed loop so compiled functions
    are reused across seeds.

    Adds to components:
        components["cf"]["sigma_values"]  : (n_values,)
        components["cf"]["n_samples"]     : int
        components["cf"]["entries"]       : list of n_values dicts, each with
            "k_eval"      : batched dev-only eval for this sigma_dev
            "k_mut_evals" : list of n_values batched mut evals (one per sigma_mut)
    """
    import equinox as eqx
    from scripts.run_experiment import make_task

    cfg         = components["cfg"]
    policy      = components["policy"]
    mutation_fn = components["mutation_fn"]

    sigma_values = np.geomspace(min_val, 1.0, n_values)

    def _make_mut_eval(tsk, mut_fn):
        def _f(g, k):
            km, ke = jr.split(k)
            return tsk.eval(mut_fn(g, km), ke, None)
        return _f

    entries = []
    for i, sigma_dev in enumerate(sigma_values):
        print(f"  Building CF evals sigma_dev={sigma_dev:.4f} ({i+1}/{n_values}) …")
        cf_policy = eqx.tree_at(lambda p: p.sigma, policy, float(sigma_dev))
        cf_task   = make_task(cfg, cf_policy)

        eval_fn = jax.jit(lambda g, k, t=cf_task: t.eval(g, k, None))

        k_eval = jax.jit(jax.vmap(
            jax.jit(lambda g, k, ef=eval_fn:
                jax.vmap(ef, in_axes=(0, None))(g, jr.split(k, n_samples))),
            in_axes=(0, None)))

        for sigma_mut in sigma_values:
            cf_mut = eqx.tree_at(lambda m: m.sigma_mut, mutation_fn, jnp.asarray(sigma_mut))

            eval_fn = jax.jit(lambda g, k: cf_task.eval(g, k, None))
            mut_eval_fn = _make_mut_eval(cf_task, cf_mut)

            n = 128
            # k_eval(genotypes, key): for each genotype, sample n evaluations
            k_eval = jax.jit(lambda g, k: jax.vmap(eval_fn, in_axes=(None,0))(g, jr.split(k, n)))
            k_mut_eval = jax.jit(lambda g, k: jax.vmap(mut_eval_fn, in_axes=(None,0))(g, jr.split(k, n)))

            batched_k_eval = jax.jit(jax.vmap(k_eval, in_axes=(0,None)))
            batched_k_mut_eval = jax.jit(jax.vmap(k_mut_eval, in_axes=(0,None)))

            entries.append({"batched_k_eval": batched_k_eval, "batched_k_mut_eval": batched_k_mut_eval, 
                           "sigma_dev": sigma_dev, "sigma_mut": sigma_mut})

    components["cf"] = {
        "sigma_values": sigma_values,
        "n_samples":    n_samples,
        "entries":      entries,
    }
    return components


def counterfactual_analysis(genotypes, components: dict, subsample: int = 256) -> dict:
    """
    Run counterfactual analysis using pre-built eval functions in components["cf"].

    Parameters
    ----------
    genotypes  : pytree (N, ...)  evolved genotypes for one seed
    components : dict containing components["cf"] built by build_cf_components
    subsample  : number of genotypes sampled with replacement (default 256)

    Returns
    -------
    dict:
        "dev_samples" : (n_entries, subsample, n_samples, 2)
        "mut_samples" : (n_entries, subsample, n_samples, 2)
        "indices"     : (subsample,) sampled indices into the original array
    """
    cf      = components["cf"]
    entries = cf["entries"]
    N       = jax.tree.leaves(genotypes)[0].shape[0]

    indices   = np.random.default_rng(0).choice(N, size=subsample, replace=True)
    genotypes = jax.tree.map(lambda x: x[indices], genotypes)

    dev_samples = np.zeros((len(entries), subsample, 128, 2))
    mut_samples = np.zeros((len(entries), subsample, 128, 2))

    for i, entry in enumerate(entries):
        _, _dev_samples, _ = entry["batched_k_eval"](genotypes, jr.key(0))
        dev_samples[i] = np.asarray(_dev_samples)
        _, _mut_samples, _ = entry["batched_k_mut_eval"](genotypes, jr.key(0))
        mut_samples[i] = np.asarray(_mut_samples)

    return {
        "dev_samples": dev_samples,
        "mut_samples": mut_samples,
        "indices":     indices,
    }
