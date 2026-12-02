"""Run (or resume) an experiment: one config = one experiment.

    uv run python -m scripts.run_experiment configs/<xx>/<cfg>.yml [--seeds 0-4] [--combo I] [--set a.b=v ...]

By default runs every sweep combo x every seed of the config (`seeds: "0-9"`, default "0"), one after
the other. Finished runs are skipped and interrupted ones resume from their last checkpoint, so the
same command also adds seeds / sweep values, or extends runs (higher `train_steps`).

  --seeds "0-4" | "0,3"  seeds to run instead of those of the config
  --combo I              only this sweep combo (see --list)
  --task-id T            a single run (default: $SLURM_ARRAY_TASK_ID if set, unless --seeds or --combo
                         is given): combo = T % n_combos, seed = T // n_combos
  --set a.b=v ...        override config entries. Recorded in config.yaml; mostly for debugging, an
                         actual change of protocol deserves its own config.
  --list                 print the sweep combos and exit
  --smoke                2 generations of every combo + checkpoint reload, in a temporary folder that is
                         deleted afterwards. Never writes to data/.

Output: data/<xx>/<cfg>/[<combo>/]seed_<N>/ (layout: src/log.py).
"""
import argparse, math, os, sys, tempfile, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import jax
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.config import (RESOLVED_KEYS, apply_overrides, check_config, data_dir, load_config, parse_seeds,
                        section)
from src.experiment import build
from src.log import ExperimentManager, load_tree, saved_gens, unwrap_keys
from src.plot import plot_repertoire
from src.sweep import expand, task_to_combo_seed

SMOKE_OVERRIDES = {"train_steps": 2, "logging": {"every": 1, "chunk_size": 1}, "checkpoints": {"every": 1}}


def write_sweep_index(exp_dir: Path, combos):
    """<experiment>/sweep.yaml: list of combos (atomic: parallel jobs all write it)."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    tmp = exp_dir / f".sweep.yaml.{os.getpid()}"
    tmp.write_text(yaml.safe_dump([{"index": i, "name": n, "params": p} for i, (n, _, p) in enumerate(combos)],
                                  sort_keys=False))
    tmp.replace(exp_dir / "sweep.yaml")


def check_resume(run_dir: Path, config: dict):
    """An existing run only continues with the same config (`train_steps` may be changed)."""
    saved = load_config(run_dir / "config.yaml")
    ignored = {"train_steps", "slurm"}
    changed = sorted(k for k in (set(saved) | set(config)) - ignored if saved.get(k) != config.get(k))
    if changed:
        sys.exit(f"Config of the existing run {run_dir} differs from the current one ({', '.join(changed)}).\n"
                 "Use a new config for a new experiment, or delete the run folder.")


def save_figure(run_dir: Path, repertoire):
    fig, ax = plt.subplots()
    plot_repertoire(repertoire, ax=ax)
    fig.savefig(run_dir / "repertoire_fitness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_one(config: dict, run_dir: Path, smoke: bool = False):
    """Run (or resume) one seed of one combo."""
    if (run_dir / "config.yaml").exists():
        check_resume(run_dir, config)
    train_steps = config["train_steps"]
    done = saved_gens(run_dir / "ckpts")
    if done and done[-1] >= train_steps:
        print(f"[run] {run_dir}: already done ({done[-1]} generations)")
        return

    logging, ckpts, samples, evaluation = (section(config, s) for s in
                                           ("logging", "checkpoints", "samples", "evaluation"))
    # Chunk length: the largest divisor of all the saving periods that is <= chunk_size, so that every
    # save falls on a chunk boundary and train_chunk is compiled for (almost always) one length.
    period = math.gcd(ckpts["every"], samples["every"] if samples else 0)
    chunk = max(d for d in range(1, min(period, logging["chunk_size"]) + 1) if period % d == 0)

    print(f"[run] {run_dir} | devices: {jax.devices()} | {'resuming' if done else 'new run'}")
    exp = build(config)
    with ExperimentManager(run_dir, config, keep_last=ckpts["keep_last"], record_git=not smoke) as mgr:
        if done:
            step = done[-1]
            state = load_tree(mgr.ckpt_dir / f"gen-{step}.eqx", exp.state_like)
            mgr.truncate(step)
            print(f"[run] resumed from generation {step}")
        else:
            step = 0
            mgr.truncate(-1)   # started before, but stopped before the first checkpoint
            state = exp.init_fn(jr.key(config["seed"]))
            if samples:
                mgr.save_sample(0, exp.sample_fn(state))
            for name, (_, record_fn) in exp.records.items():
                mgr.save_record(name, np.array([0]), {k: np.asarray(v)[None] for k, v in jax.jit(record_fn)(state).items()})

        t0, last_print, start, last = time.time(), 0.0, step, {}
        while step < train_steps:
            n = min(chunk - step % chunk, train_steps - step)
            state, metrics, eval_metrics, recorded = exp.train_chunk(state, n)
            metrics, eval_metrics, recorded = jax.device_get((metrics, eval_metrics, recorded))
            steps, rows = [], []
            for i in range(n):
                g = step + i + 1
                computed = {}   # the rows of the other generations are zeros (not computed)
                if g % logging["every"] == 0:
                    computed.update(metrics)
                    last = {k: float(metrics[k][i]) for k in ("coverage", "avg_fitness") if k in metrics}
                if evaluation and g % evaluation["every"] == 0:
                    computed.update(eval_metrics)
                if computed:
                    steps.append(g)
                    rows.append({k: v[i] for k, v in computed.items()})
            mgr.log(steps, rows)
            gens = np.arange(step + 1, step + n + 1)
            for name, (every, _) in exp.records.items():
                kept = gens % every == 0
                mgr.save_record(name, gens[kept], {k: v[kept] for k, v in recorded[name].items()})
            step += n

            if samples and step % samples["every"] == 0:
                mgr.save_sample(step, exp.sample_fn(state))
            if step % ckpts["every"] == 0 or step == train_steps:
                mgr.save_checkpoint(step, state)
            if time.time() - last_print > 10 or step == train_steps:
                last_print = time.time()
                summary = " | ".join(f"{k} {v:.4g}" for k, v in last.items())   # last computed values
                print(f"gen {step:>7d}/{train_steps} | {summary} | {(step - start) / (last_print - t0):.2f} gen/s",
                      flush=True)

        if smoke:   # checkpoint and sample round trip
            same = lambda a, b: jax.tree.all(jax.tree.map(lambda x, y: np.array_equal(x, y, equal_nan=x.dtype.kind == "f"),
                                                          *(jax.device_get(unwrap_keys(t)) for t in (a, b))))
            if not same(load_tree(mgr.ckpt_dir / f"gen-{step}.eqx", exp.state_like), state):
                raise RuntimeError("Smoke test: the reloaded checkpoint differs from the state.")
            if samples and not same(load_tree(mgr.samples_dir / f"gen-{step}.eqx", exp.sample_like), exp.sample_fn(state)):
                raise RuntimeError("Smoke test: the reloaded sample differs.")
        save_figure(mgr.dir, jax.device_get(state.repertoire))
    print("[run] done")


def smoke_test(combos):
    with tempfile.TemporaryDirectory(prefix="ednn-smoke-") as tmp:
        for i, (name, config, _) in enumerate(combos):
            print(f"[smoke] combo {i + 1}/{len(combos)}: {name or '(no sweep)'}")
            config.update({**SMOKE_OVERRIDES, "seed": 0})
            for s in ("samples", "population", "evaluation"):
                if config.get(s):
                    config[s] = {**config[s], "every": 1}
            run_one(config, Path(tmp) / f"combo_{i}", smoke=True)
    print(f"[smoke] PASSED ({len(combos)} combo(s))")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--seeds", default=None)
    p.add_argument("--combo", type=int, default=None)
    p.add_argument("--task-id", type=int, default=None)
    p.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--list", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    base = apply_overrides(load_config(args.config), args.overrides)
    if set(base) & RESOLVED_KEYS:
        p.error(f"{sorted(set(base) & RESOLVED_KEYS)} are set by the runner; use `seeds` / `sweep_on` in the config.")
    seeds = parse_seeds(base.pop("seeds", 0) if args.seeds is None else args.seeds)
    base.pop("seeds", None)
    combos = expand(base)
    for _, config, _ in combos:
        check_config(config)
    n = len(combos)

    if args.list:
        for i, (name, _, params) in enumerate(combos):
            print(f"combo {i}: {name or '(no sweep)'}  {params}")
        print(f"{n} combo(s) x {len(seeds)} seed(s) = {n * len(seeds)} run(s); task id = seed * {n} + combo")
        return
    if args.smoke:
        return smoke_test(combos)

    if args.combo is not None and not 0 <= args.combo < n:
        p.error(f"--combo {args.combo} out of range [0, {n}).")
    explicit = args.seeds is not None or args.combo is not None
    if args.task_id is not None and explicit:
        p.error("--task-id cannot be combined with --seeds / --combo.")
    task_id = args.task_id
    if task_id is None and not explicit and "SLURM_ARRAY_TASK_ID" in os.environ:
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if task_id is not None:
        todo = [task_to_combo_seed(task_id, n)]
    else:
        todo = [(c, s) for s in seeds for c in (range(n) if args.combo is None else [args.combo])]

    exp_dir = data_dir(args.config)
    if combos[0][0] is not None:
        write_sweep_index(exp_dir, combos)
    for combo, seed in todo:
        name, config, params = combos[combo]
        config = {**config, "seed": seed}
        if name is not None:
            config["sweep"] = {"name": name, "params": params}
        if "SLURM_JOB_ID" in os.environ:
            config["slurm"] = {k: os.environ.get(f"SLURM_{k.upper()}") for k in
                               ("job_id", "array_job_id", "array_task_id", "job_nodelist")}
        run_one(config, (exp_dir / name if name else exp_dir) / f"seed_{seed}")


if __name__ == "__main__":
    main()
