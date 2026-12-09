"""Submit all the (sweep combo, seed) runs of a config as one SLURM job array. Run on the login node:

    uv run python -m scripts.submit configs/<xx>/<cfg>.yml [--seeds 0-4] [--combos 1,3] [--set a.b=v ...] [--dry-run] [sbatch options]

--seeds: seeds to run (default 0), e.g. "0-4", "0,3,7" or "10-19" (to add seeds).
--combos: sweep combos to run (default all; indices of --dry-run), same syntax, e.g. "1,3,5" (to add combos).
--per-gpu K: K runs in parallel on each GPU (one array task = K runs, XLA memory preallocation off).
    Each run then logs to logs/<job>_<array job id>_task<id>.out.
--max-queued N: the cluster refuses more than 100 running + pending tasks per user (array tasks count
    individually). Submits in chunks so that the queue never exceeds N, polling squeue every --poll
    seconds until everything is submitted. Run it in the background, e.g.
        nohup uv run python -m scripts.submit <config> --max-queued 100 > logs/submit_<name>.log 2>&1 &

Every other option goes to sbatch, written as --option=value, e.g. --time=01:00:00. Defaults are in
scripts/run_experiment.sbatch; --job-name defaults to the config path (configs/a/b.yml -> a-b).
"""
import argparse, getpass, shlex, subprocess, time
from pathlib import Path

from src.config import (REPO_ROOT, apply_overrides, check_config, data_dir, load_config, parse_seeds)
from src.sweep import combo_seed_to_task, expand

SBATCH_SCRIPT = "scripts/run_experiment.sbatch"


def compress(ids: list[int]) -> str:
    """[0,1,2,5,7,8] -> '0-2,5,7-8' (SLURM --array syntax)."""
    out, start = [], None
    for i, x in enumerate(ids):
        if start is None:
            start = x
        if i + 1 == len(ids) or ids[i + 1] != x + 1:
            out.append(f"{start}-{x}" if x != start else str(x))
            start = None
    return ",".join(out)


def queued_tasks() -> int:
    """Number of the user's jobs in the queue, array tasks counted individually."""
    out = subprocess.run(["squeue", "-h", "-r", "-u", getpass.getuser(), "-o", "%i"],
                         capture_output=True, text=True, check=True).stdout
    return len(out.split())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("config", type=Path)
    p.add_argument("--seeds", default="0")
    p.add_argument("--combos", default=None, help="sweep combo indices (default all), e.g. 1,3,5 or 0-5")
    p.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--per-gpu", type=int, default=1)
    p.add_argument("--max-queued", type=int, default=None)
    p.add_argument("--poll", type=int, default=120)
    p.add_argument("--dry-run", action="store_true", help="print the runs and the sbatch command only")
    args, sbatch_opts = p.parse_known_args()
    bad = [o for o in sbatch_opts if not o.startswith("-")]
    if bad:
        p.error(f"unexpected arguments {bad}; write sbatch options as --option=value.")
    if args.per_gpu < 1:
        p.error("--per-gpu must be >= 1")
    if args.max_queued is not None and (args.max_queued < 1 or args.per_gpu != 1):
        p.error("--max-queued must be >= 1 and only works with --per-gpu 1")

    config = apply_overrides(load_config(args.config), args.overrides)
    combos = expand(config)
    for _, c, _ in combos:   # fail here rather than in every job
        check_config(c)
    seeds = parse_seeds(args.seeds)
    n = len(combos)
    chosen = range(n) if args.combos is None else parse_seeds(args.combos)
    if any(not 0 <= c < n for c in chosen):
        p.error(f"--combos out of range [0, {n}).")
    task_ids = sorted(combo_seed_to_task(c, s, n) for s in seeds for c in chosen)
    for c, (name, _, params) in enumerate(combos):
        print(f"{'' if c in chosen else '(skipped) '}combo {c}: {name or '(no sweep)'}  {params}")
    print(f"{len(chosen)} combo(s) x {len(seeds)} seed(s) = {len(task_ids)} run(s)")

    if not any(o.startswith(("--job-name", "-J")) for o in sbatch_opts):
        name = "-".join(data_dir(args.config).relative_to(REPO_ROOT / "data").parts)
        sbatch_opts = [f"--job-name={name}"] + sbatch_opts

    def submit(array: str):
        cmd = ["sbatch", f"--array={array}", *sbatch_opts, SBATCH_SCRIPT, str(args.config.resolve())]
        if args.overrides:
            cmd += ["--set", *args.overrides]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True, cwd=REPO_ROOT)

    if args.per_gpu > 1:   # array index j runs the task ids [j*K, (j+1)*K) of the exported list
        sbatch_opts = [f"--export=ALL,EDNN_PER_GPU={args.per_gpu},EDNN_TASK_IDS={':'.join(map(str, task_ids))}",
                       *sbatch_opts]
        n_groups = -(-len(task_ids) // args.per_gpu)
        print(f"{args.per_gpu} runs per GPU: {n_groups} array task(s)")
        submit(f"0-{n_groups - 1}")
    elif args.max_queued is None:
        submit(compress(task_ids))
    else:
        while task_ids:
            room = args.max_queued - (0 if args.dry_run else queued_tasks())
            if room > 0:
                chunk, task_ids = task_ids[:room], task_ids[room:]
                print(time.strftime("%H:%M:%S"), f"{len(chunk)} run(s), {len(task_ids)} left")
                submit(compress(chunk))
            if task_ids and not args.dry_run:
                time.sleep(args.poll)
        print(time.strftime("%H:%M:%S"), "all runs submitted", flush=True)


if __name__ == "__main__":
    main()
