"""Config files: loading, overrides, validation, seeds and data folder.

No JAX import here: scripts/submit.py uses this on the cluster login node.
"""
import copy, re
from pathlib import Path
from typing import Any

import yaml

from .sweep import EXCLUDE_KEY, SWEEP_KEY

REPO_ROOT = Path(__file__).resolve().parent.parent


class _Loader(yaml.SafeLoader):
    pass

# PyYAML follows YAML 1.1, where `2e-3` (no dot) is a *string*. Resolve such numbers as floats.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                   |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
                   |\.[0-9_]+(?:[eE][-+][0-9]+)?
                   |[-+]?\.(?:inf|Inf|INF)
                   |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."))

REQUIRED_KEYS = {"N", "K", "train_steps", "policy", "task", "repertoire", "mutation"}
OPTIONAL_KEYS = {"nb_centroids", "nb_init_genotypes", "crossover", "pairing", "intervention",
                 "logging", "checkpoints", "samples", "population", "genealogy", "evaluation", SWEEP_KEY, EXCLUDE_KEY}
RESOLVED_KEYS = {"seed", "sweep", "slurm"}   # only in the config.yaml of a run

# What is written during a run. `samples`, `population`, `genealogy` and `evaluation` are
# off when absent (or null / false).
LOGGING_DEFAULTS = {"every": 1, "chunk_size": 100}
CHECKPOINT_DEFAULTS = {"every": 500, "keep_last": 1}
SAMPLES_DEFAULTS = {"every": None, "size": 16}
POPULATION_DEFAULTS = {"every": None, "projection_dim": 128}
EVALUATION_DEFAULTS = {"every": 1, "sample_size": 0, "K": None}


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.load(f, Loader=_Loader)


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply `section.key=value` overrides (value parsed as YAML), returning a new config."""
    config = copy.deepcopy(config)
    for o in overrides:
        path, eq, value = o.partition("=")
        if not eq:
            raise ValueError(f"Override must look like 'a.b=value', got '{o}'.")
        *parents, leaf = path.split(".")
        d = config
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = yaml.load(value, Loader=_Loader)
    return config


def check_config(config: dict[str, Any]):
    """Fail early on typos: an unknown key would otherwise be silently ignored."""
    if "iterates_on" in config:
        raise ValueError("`iterates_on` is replaced by a `sweep_on` section (see src/sweep.py).")
    missing = REQUIRED_KEYS - set(config)
    unknown = set(config) - REQUIRED_KEYS - OPTIONAL_KEYS - RESOLVED_KEYS
    if missing or unknown:
        raise ValueError(f"Config: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}.")
    for name in ("logging", "checkpoints", "samples", "population", "evaluation"):
        section(config, name)
    if type(config.get("genealogy", False)) is not bool:
        raise ValueError(f"`genealogy` must be true or false, got {config['genealogy']!r}.")
    if config.get("genealogy") and config["repertoire"]["which"] == "ga":
        raise ValueError("`genealogy` needs fixed niches: the `ga` repertoire reorders its individuals.")
    if config["repertoire"]["which"] == "ga" and (config.get("intervention") or {}).get("which") not in (None, "warmup_viability"):
        raise ValueError("The `ga` repertoire has no niches: `warmup_viability` is the only intervention that supports it.")


def section(config: dict[str, Any], name: str) -> dict[str, Any] | None:
    """`logging` / `checkpoints` / `samples` / `population` / `evaluation` section completed with its
    defaults (None for samples / population / evaluation when off)."""
    defaults = {"logging": LOGGING_DEFAULTS, "checkpoints": CHECKPOINT_DEFAULTS,
                "samples": SAMPLES_DEFAULTS, "population": POPULATION_DEFAULTS, "evaluation": EVALUATION_DEFAULTS}[name]
    given = config.get(name) or {}
    if set(given) - set(defaults):
        raise ValueError(f"Unknown keys in config section `{name}`: {sorted(set(given) - set(defaults))}.")
    out = {**defaults, **given}
    if (name in ("samples", "population") and not given) or (name == "evaluation" and not out["sample_size"]):
        return None
    for k in ("every", "chunk_size", "size", "projection_dim"):
        if k in out and (type(out[k]) is not int or out[k] < 1):
            raise ValueError(f"`{name}.{k}` must be a positive integer, got {out[k]!r}.")
    return out


def data_dir(config_path: str | Path) -> Path:
    """configs/<xx>/<cfg>.yml -> data/<xx>/<cfg> (a config outside configs/: data/<cfg>)."""
    path = Path(config_path).resolve()
    configs = REPO_ROOT / "configs"
    rel = path.relative_to(configs) if path.is_relative_to(configs) else Path(path.name)
    return REPO_ROOT / "data" / rel.with_suffix("")


def parse_seeds(spec: Any) -> list[int]:
    """"0-4", "0,3,7-9", 3 or [0, 1] -> sorted list of seeds."""
    if isinstance(spec, list):
        return sorted(set(int(s) for s in spec))
    seeds = set()
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        seeds.update(range(int(a), int(b or a) + 1))
    return sorted(seeds)
