"""Rename the combo folders of an experiment after an axis was added to its `sweep_on`. Login node, no JAX:

    uv run python -m scripts.migrate_sweep configs/<xx>/<cfg>.yml [--dry-run]

Adding an axis renames every combo (e.g. decay=0.0 -> decay=0.0_sigma=0.05), so the runs already done would not
be found anymore. Each existing combo folder that is not a combo of the current sweep is matched, by the content of
the config.yaml of its runs, to the one combo of the current sweep with the same resolved config (`seed`, `sweep`,
`slurm` and `train_steps` aside). The folder is renamed and the `sweep` entry (name, params) of the config.yaml of
each of its runs is rewritten, so that the runner resumes / skips them. Nothing is changed if a folder matches no
combo or several, or if the target folder exists. Run it when no job of the experiment is running.
"""
import argparse
from pathlib import Path

import yaml

from src.config import data_dir, load_config
from src.sweep import expand

IGNORED = {"seed", "sweep", "slurm", "train_steps"}


def strip(config: dict) -> dict:
    return {k: v for k, v in config.items() if k not in IGNORED}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--dry-run", action="store_true", help="print the renames only")
    args = p.parse_args()

    combos = expand(load_config(args.config))
    if combos[0][0] is None:
        p.error("the config has no sweep.")
    exp_dir = data_dir(args.config)
    names = {n for n, _, _ in combos}
    plan = []       # (old folder, new name, params, runs)
    for folder in sorted(d for d in exp_dir.iterdir() if d.is_dir() and d.name not in names):
        runs = sorted(folder.glob("seed_*/config.yaml"))
        if not runs:
            continue
        saved = [strip(load_config(r)) for r in runs]
        if any(s != saved[0] for s in saved[1:]):
            raise SystemExit(f"{folder}: its runs have different configs.")
        match = [(n, params) for n, c, params in combos if strip(c) == saved[0]]
        if len(match) != 1:
            raise SystemExit(f"{folder}: matches {len(match)} combos of the current sweep ({[n for n, _ in match]}).")
        name, params = match[0]
        if (exp_dir / name).exists():
            raise SystemExit(f"{folder}: the target {exp_dir / name} exists.")
        plan.append((folder, name, params, runs))
    if len({name for _, name, _, _ in plan}) != len(plan):
        raise SystemExit("Several folders match the same combo.")
    if not plan:
        print("Nothing to migrate.")
        return

    for folder, name, params, runs in plan:
        print(f"{folder.name} -> {name}  ({len(runs)} runs)")
        if args.dry_run:
            continue
        for r in runs:
            config = load_config(r)
            config["sweep"] = {"name": name, "params": params}
            r.write_text(yaml.safe_dump(config, sort_keys=False))
        folder.rename(exp_dir / name)
    if not args.dry_run:      # same index as scripts/run_experiment.py writes
        (exp_dir / "sweep.yaml").write_text(yaml.safe_dump(
            [{"index": i, "name": n, "params": p} for i, (n, _, p) in enumerate(combos)], sort_keys=False))
    print("dry run, nothing changed" if args.dry_run else f"{len(plan)} folder(s) renamed")


if __name__ == "__main__":
    main()
