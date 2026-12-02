"""Experiment bookkeeping on plain files: config, git provenance, metrics, checkpoints, samples.

Run directory layout (one seed of one sweep combo):
    data/<experiment>/[<combo>/]seed_<N>/
        config.yaml              resolved config (plain values; everything is rebuilt from it)
        git.yaml, git.diff       commit, branch, dirty flag, start time (one record per start);
                                 uncommitted changes vs HEAD
        metrics.jsonl            one JSON object per logged generation: {"step": ..., "<metric>": ...}
        ckpts/gen-<G>.eqx        full TrainState, last `keep_last`
        samples/gen-<G>.eqx      TrainState whose repertoire is a small sample, all kept
        population/gen-<G>.npz   whole population, compressed (src/qd/record.py); one file per chunk,
        genealogy/gen-<G>.npz    parent niche of every newborn; G = last generation of the chunk

`step` / `<G>` = number of generations done (gen-0 = initial repertoire).
Read runs back with `src.experiment.load_run`.
"""
import json, re, subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml

_GEN_RE = re.compile(r"gen-(\d+)\.(?:eqx|npz)$")
RECORDS = ("population", "genealogy")


# ---------------------------------------------------------------------------
# Git provenance
# ---------------------------------------------------------------------------

def _git(*args: str, cwd: Path) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              errors="replace", check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_info() -> tuple[dict[str, Any], str | None]:
    """(info dict, diff vs HEAD or None) for this repository."""
    here = Path(__file__).resolve().parent
    commit = _git("rev-parse", "HEAD", cwd=here)
    if commit is None:
        return {"commit": None}, None
    top = Path((_git("rev-parse", "--show-toplevel", cwd=here) or str(here)).strip())
    untracked = [f for f in (_git("ls-files", "-z", "--others", "--exclude-standard", cwd=top) or "").split("\0") if f]
    diff = _git("diff", "HEAD", "--irreversible-delete", cwd=top) or ""  # no content for deleted files
    # `git diff HEAD` ignores untracked files: append them as new-file diffs (text files < 1 MB).
    for f in untracked:
        if not (top / f).is_file() or (top / f).stat().st_size > 1_000_000:
            continue
        # --no-index exits with 1 when files differ, so no check=True here.
        out = subprocess.run(["git", "diff", "--no-index", "--", "/dev/null", f], cwd=top,
                             capture_output=True, text=True, errors="replace").stdout
        if "Binary files" not in out:
            diff += out
    return {"commit": commit.strip(),
            "branch": (_git("rev-parse", "--abbrev-ref", "HEAD", cwd=top) or "").strip(),
            "dirty": bool(diff),
            "untracked": untracked}, diff or None


# ---------------------------------------------------------------------------
# Pytree files
# ---------------------------------------------------------------------------

def _is_key(x: Any) -> bool:
    return hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jax.dtypes.prng_key)


def unwrap_keys(tree: Any) -> Any:
    """Typed PRNG keys -> raw key data (serialisable)."""
    return jax.tree.map(lambda x: jr.key_data(x) if _is_key(x) else x, tree)


def save_tree(path: Path, tree: Any):
    tmp = path.with_name(path.name + ".tmp")   # atomic: a killed job never leaves a truncated file
    with open(tmp, "wb") as f:
        eqx.tree_serialise_leaves(f, unwrap_keys(tree))
    tmp.replace(path)


def load_tree(path: Path, like: Any) -> Any:
    """Load a pytree saved by `save_tree`; `like` has its structure (ShapeDtypeStruct leaves ok)."""
    with open(path, "rb") as f:
        data = eqx.tree_deserialise_leaves(f, jax.eval_shape(unwrap_keys, like))
    return jax.tree.map(lambda l, x: jr.wrap_key_data(x) if _is_key(l) else x, like, data)


def saved_gens(folder: Path) -> list[int]:
    """Sorted generations available in a ckpts/, samples/, population/ or genealogy/ folder."""
    return sorted(int(m.group(1)) for m in (_GEN_RE.search(p.name) for p in folder.glob("gen-*")) if m)


def read_records(folder: Path) -> dict[str, np.ndarray]:
    """Concatenate the files of a population/ or genealogy/ folder along time."""
    gens = saved_gens(folder)
    if not gens:
        raise FileNotFoundError(f"No records in {folder}.")
    chunks = []
    for g in gens:
        with np.load(folder / f"gen-{g}.npz") as f:
            chunks.append({k: f[k] for k in f.files})
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def read_metrics(run_dir: str | Path) -> list[dict[str, Any]]:
    with open(Path(run_dir) / "metrics.jsonl") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

class ExperimentManager:
    # ---
    def __init__(self, run_dir: str | Path, config: dict[str, Any], keep_last: int | None = 1,
                 record_git: bool = True):
        """
        run_dir:    created if needed; an existing one is reused (metrics are appended).
        config:     resolved plain-value config, written to config.yaml.
        keep_last:  number of most recent checkpoints kept (None = all).
        record_git: write git.yaml / git.diff (off for smoke tests).
        """
        self.dir = Path(run_dir)
        self.ckpt_dir, self.samples_dir = self.dir / "ckpts", self.dir / "samples"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(exist_ok=True)
        if keep_last is not None and keep_last < 1:
            raise ValueError("checkpoints.keep_last must be >= 1, or null to keep everything.")
        self.keep_last = keep_last
        self._write_yaml("config.yaml", config)
        if record_git:
            self._record_git()
        self._metrics_file = open(self.dir / "metrics.jsonl", "a")
    # ---
    def _write_yaml(self, fname: str, obj: Any):
        text = yaml.safe_dump(obj, sort_keys=False)  # fails loudly on non-plain values
        (self.dir / fname).write_text(text)
    # ---
    def _record_git(self):
        info, diff = git_info()
        info["started_at"] = datetime.now().isoformat(timespec="seconds")
        git_file = self.dir / "git.yaml"   # one record per (re)start
        history = (yaml.safe_load(git_file.read_text()) or []) if git_file.exists() else []
        self._write_yaml("git.yaml", history + [info])
        if diff:
            (self.dir / f"git{f'.{len(history)}' if history else ''}.diff").write_text(diff)
    # ---
    def log(self, steps: list[int], rows: list[dict[str, Any]]):
        for step, row in zip(steps, rows):
            row = {k: np.asarray(v).tolist() for k, v in row.items()}
            self._metrics_file.write(json.dumps({"step": step, **row}) + "\n")
        self._metrics_file.flush()
    # ---
    def truncate(self, step: int):
        """Drop metrics, samples and records logged after generation `step` (they are about to be redone)."""
        self._metrics_file.close()
        path = self.dir / "metrics.jsonl"
        kept = []
        for line in path.read_text().splitlines():
            try:
                if json.loads(line)["step"] <= step:
                    kept.append(line + "\n")
            except json.JSONDecodeError:   # line cut by a killed job
                pass
        path.write_text("".join(kept))
        self._metrics_file = open(path, "a")
        for g in saved_gens(self.samples_dir):
            if g > step:
                (self.samples_dir / f"gen-{g}.eqx").unlink()
        for name in RECORDS:   # a checkpoint is always at the end of a chunk: whole files to drop
            for g in saved_gens(self.dir / name):
                if g > step:
                    (self.dir / name / f"gen-{g}.npz").unlink()
    # ---
    def save_checkpoint(self, step: int, state: Any):
        save_tree(self.ckpt_dir / f"gen-{step}.eqx", state)
        if self.keep_last is not None:
            for g in saved_gens(self.ckpt_dir)[:-self.keep_last]:
                (self.ckpt_dir / f"gen-{g}.eqx").unlink()
    # ---
    def save_sample(self, step: int, sample: Any):
        save_tree(self.samples_dir / f"gen-{step}.eqx", sample)
    # ---
    def save_record(self, name: str, gens: np.ndarray, record: dict[str, np.ndarray]):
        """Rows of a record for the generations `gens` (arrays with leading axis len(gens))."""
        if len(gens) == 0:
            return
        folder = self.dir / name
        folder.mkdir(exist_ok=True)
        path = folder / f"gen-{gens[-1]}.npz"
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, gens=gens, **record)
        tmp.replace(path)
    # ---
    def close(self):
        self._metrics_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
