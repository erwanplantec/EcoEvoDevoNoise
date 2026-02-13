from jax.flatten_util import ravel_pytree
import wandb
from wandb.util import generate_id
import yaml
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import matplotlib.pyplot as plt
import numpy as np
import os
import datetime
from functools import partial
import pandas as pd
import shutil
import os

from src.qd import REPERTOIRES, MUTATIONS, METRICS, compute_cvt_centroids, make_evaluation_fn
from src.intervention import INTERVENTIONS, Intervention
from src.qd.train import make_train_fn
from src.policy import POLICIES
from src.tasks import Task, TASKS
from src.log import WandbLogger
from src.plot import plot_repertoire
from src.ckpt import ckpt_fn

def get_kwargs(cfg: dict)->dict:
    return {k:v for k, v in cfg.items() if k!="which"}

def make_algo(cfg: dict):
    
    repertoire_cls = REPERTOIRES.get(cfg["repertoire"]["which"], None); assert repertoire_cls is not None
    
    mutation_cls = MUTATIONS.get(cfg["mutation"]["which"]); assert mutation_cls is not None
    mutation_fn = mutation_cls(**get_kwargs(cfg["mutation"]))

    centroids = compute_cvt_centroids(2, 10_000, cfg.get("nb_centroids", 1024), 0.0, 1.0, key=jr.key(0))

    return repertoire_cls, mutation_fn, centroids

def make_policy(cfg: dict, has_evolvable_mutation_rate: bool=False):
    
    _policy_cls = POLICIES.get(cfg["policy"]["which"], None); assert _policy_cls is not None
    if has_evolvable_mutation_rate:
        class policy_cls(_policy_cls):
            sigma_mut: jax.Array
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.sigma_mut = jnp.asarray(jnp.log(cfg["mutation"]["sigma_mut"]))
    else:
        policy_cls = _policy_cls
    policy = policy_cls(**get_kwargs(cfg["policy"]), key=jr.key(0))
    policy_fctry = lambda key: eqx.filter(policy_cls(**get_kwargs(cfg["policy"]), key=key), eqx.is_array)

    prms, _ = ravel_pytree(eqx.filter(policy, eqx.is_array))
    print(f"Number of policy parameters: {len(prms)}")

    return policy, policy_fctry

def make_task(cfg, policy)->Task:
    task_cls = TASKS.get(cfg["task"]["which"]); assert task_cls is not None
    _, sttcs = eqx.partition(policy, eqx.is_array)
    prms_to_policy = lambda prms: eqx.combine(prms, sttcs)
    task = task_cls(prms_to_policy, **get_kwargs(cfg["task"]))
    return task


def make_intervention_fn(cfg)->Intervention|None:
    intervention_cfg = cfg.get("intervention", None)
    if intervention_cfg is None:
        return None
    cls = INTERVENTIONS[intervention_cfg["which"]]
    intervention_fn = cls(**get_kwargs(intervention_cfg))
    return intervention_fn


def load_cfg(filename):
    cfg_filename = f"configs/{filename}.yml"
    with open(cfg_filename, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg
    

def run(cfg: dict, 
        random_seed: int=0,
        nb_seeds: int=1,
        log: bool|int=False,
        project: str="ednn",
        eval_freq: int=1,
        data_ckpt_freq: int=-1,
        full_ckpt_freq: int=-1,
        sampling_freq: int=-1,
        sampling_size: int=16):


    # 1. define repertoire and mutation function
    repertoire_cls, mutation_fn, centroids = make_algo(cfg)

    # 2. define policy
    policy, policy_fctry = make_policy(cfg, has_evolvable_mutation_rate=cfg["mutation"]["which"]=="evolvable")

    # 3, make task
    task = make_task(cfg, policy)

    metrics_fn = METRICS[cfg["repertoire"]["which"]]

    intervention_fn = make_intervention_fn(cfg)

    evaluation_fn = make_evaluation_fn(cfg, task, mutation_fn, intervention_fn) #type:ignore

    if log:
        logger = WandbLogger(evaluation_fn, project, evaluation_frequency=eval_freq)
        group = generate_id() 
    else: 
        logger = None
        group = None

    KEY = jr.key(random_seed)
    keys = jr.split(KEY, nb_seeds)
    
    # setup ckpting
    do_data_ckpt = data_ckpt_freq > 0
    do_full_ckpt = full_ckpt_freq > 0
    do_sampling = sampling_freq > 0
    ckpting = do_data_ckpt or do_full_ckpt or do_sampling
    
    if ckpting:
        if log:
            assert group is not None
            subfolder = group
        else:
            subfolder = datetime.datetime.now().strftime('%d_%m_%y-%H_%M_%S')
        group_data_folder = f"data/{subfolder}"
    else:
        group_data_folder=None

    for r in range(nb_seeds):
        if ckpting:
            print("saving to ", group_data_folder)
            data_ckpt_folder = f"{group_data_folder}/{r}/data"
            full_ckpt_folder = f"{group_data_folder}/{r}/ckpts"
            samples_ckpt_folder = f"{group_data_folder}/{r}/samples"
            os.makedirs(data_ckpt_folder, exist_ok=True)
            os.makedirs(full_ckpt_folder, exist_ok=True)
            os.makedirs(samples_ckpt_folder, exist_ok=True)
            if do_data_ckpt:
                data_ckpt_fn = partial(ckpt_fn, 
                                       folder=data_ckpt_folder,
                                       frequency=data_ckpt_freq,
                                       clbk_fn=lambda state: eqx.tree_at(lambda s: s.repertoire.genotypes, state, None))
            if do_full_ckpt:
                full_ckpt_fn = partial(ckpt_fn, 
                                       folder=full_ckpt_folder,
                                       frequency=full_ckpt_freq)
            if do_sampling:
                sample_fn = partial(ckpt_fn,
                                    folder=samples_ckpt_folder,
                                    frequency=sampling_freq,
                                    clbk_fn= lambda state: state.replace(repertoire=state.repertoire.select(state.key, sampling_size)))
            def _ckpt_fn(state):
                if do_data_ckpt:
                    data_ckpt_fn(state)
                if do_full_ckpt:
                    full_ckpt_fn(state)
                if do_sampling:
                    sample_fn(state)
        else:
            _ckpt_fn = None #type:ignore

        train_fn = make_train_fn(repertoire_cls,
                                 mutation_fn,
                                 task, 
                                 policy_fctry,
                                 centroids=centroids,
                                 N=cfg["N"],
                                 K=cfg["K"],
                                 nb_init_genotypes=cfg.get("nb_init_genotypes", cfg["N"]),
                                 metrics_fn=metrics_fn,
                                 intervention_fn=intervention_fn,
                                 logger=logger, 
                                 train_steps=cfg["train_steps"],
                                 return_trace=False,
                                 repertoire_kwargs=get_kwargs(cfg["repertoire"]),
                                 ckpt_fn=_ckpt_fn if ckpting else None)
        
        key = keys[r]
        
        if log:
            assert logger is not None
            cfg["key_data"] = jr.key_data(key)
            logger.init(cfg, group=group)

        final_state, _ = jax.block_until_ready(train_fn(key))

        if log:
            fig, ax = plt.subplots()
            plot_repertoire(final_state.repertoire, ax=ax)
            wandb.log({"repertoire_fitness": wandb.Image(fig)})

            if hasattr(final_state.repertoire, "spe_scores"):
                fig, ax = plt.subplots()
                plot_repertoire(final_state.repertoire, ax=ax, color_attr="spe_scores")
                wandb.log({"repertoire_spe": wandb.Image(fig)})

            assert logger is not None

            run_path = wandb.run.path #type:ignore
            
            logger.finish()

            run = wandb.Api().run(run_path)
            hist: pd.DataFrame = run.history()
            for var_name in hist.columns:
                if var_name.startswith("_"): continue
                vals = hist[var_name].values
                try:
                    run.summary[f"auc_{var_name}"] = np.mean(vals) #type: ignore
                except:
                    continue
            run.summary.update()

            try:
                os.system("uv run python -m wandb sync --clean-force --clean-old-hours 0")
            except:
                pass
    if ckpting:
        assert isinstance(group_data_folder, str)
        shutil.make_archive(group_data_folder, "zip", "data", f"{group_data_folder.split("/")[-1]}")
        shutil.rmtree(group_data_folder)


def main(cfg: dict, 
         random_seed: int=0,
         nb_seeds: int=1,
         log: bool|int=False,
         project: str="ednn",
         data_ckpt_freq: int=-1,
         full_ckpt_freq: int=-1,
         sampling_freq: int=-1,
         sampling_size: int=16,
         eval_freq: int=1):
    
    iterates_on = cfg.get("iterates_on", None)
    np.random.seed(random_seed)

    if iterates_on is None:
        run(cfg=cfg, 
            random_seed=random_seed, 
            nb_seeds=nb_seeds, 
            log=log, 
            project=project, 
            data_ckpt_freq=data_ckpt_freq, 
            full_ckpt_freq=full_ckpt_freq, 
            sampling_freq=sampling_freq, 
            sampling_size=sampling_size,
            eval_freq=eval_freq)

    elif isinstance(iterates_on, str):
        cfg_path = iterates_on.split(".")
        values = cfg[cfg_path[0]]
        for step in cfg_path[1:]:
            values = values[step]

        if isinstance(values, str) and values.startswith("range"):
            start, stop, steps = values.replace("range", "").strip("()").split(",")
            values = np.linspace(float(start), float(stop), int(steps))

        elif isinstance(values, str) and values.startswith("random"):
            minval, maxval, samples = values.replace("random", "").strip("()").split(",")
            minval, maxval, samples = float(minval), float(maxval), int(samples)
            values = np.random.rand(samples) * (maxval-minval) + minval

        for value in values: 
            _cfg = cfg
            for step in cfg_path[:-1]:
                _cfg = _cfg[step]
            _cfg[cfg_path[-1]] = value
            run(cfg=_cfg, 
                random_seed=random_seed, 
                nb_seeds=nb_seeds, 
                log=log, 
                project=project, 
                data_ckpt_freq=data_ckpt_freq, 
                full_ckpt_freq=full_ckpt_freq, 
                sampling_freq=sampling_freq, 
                sampling_size=sampling_size,
                eval_freq=eval_freq)

    elif isinstance(iterates_on, list): #do grid exploration
        
        raise NotImplementedError("grid exploration not implemented")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("cfg_file")
    parser.add_argument("-l", "--log", default=1, type=int)
    parser.add_argument("-p", "--project", default="ednn", type=str)
    parser.add_argument("-n", "--name", default="", type=str)
    parser.add_argument("-r", "--reps", default=1, type=int)
    parser.add_argument("-s", "--seed", default=0, type=int)
    parser.add_argument("-dcf", "--data_ckpt_frequency", type=int, default=-1)
    parser.add_argument("-fcf", "--full_ckpt_frequency", type=int, default=-1)
    parser.add_argument("-sf", "--sample_frequency", type=int, default=-1)
    parser.add_argument("-ss", "--sample_size", type=int, default=16)
    parser.add_argument("-ef", "--eval_frequency", type=int, default=1)

    args = parser.parse_args()	
    cfg = load_cfg(args.cfg_file)
    main(cfg=cfg, 
         random_seed=args.seed, 
         nb_seeds=args.reps, 
         log=bool(args.log), 
         project=args.project,
         data_ckpt_freq=args.data_ckpt_frequency, 
         full_ckpt_freq=args.full_ckpt_frequency,
         sampling_freq=args.sample_frequency,
         sampling_size=args.sample_size,
         eval_freq=args.eval_frequency)