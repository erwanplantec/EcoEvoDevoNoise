"""Web interface to browse the experiments.

    uv run --group webui python webui/server.py [--data data] [--host 127.0.0.1] [--port 8000]

then open http://127.0.0.1:8000. Every run folder under --data (config.yaml, layout: src/log.py) is
listed, finished or not. Folders show their conditions / runs and their metrics against generations
(mean and min..max over the runs of a condition); runs show their metrics, saved data, config and git
provenance. The note of the experiment (notes/experiments/<xx>/<cfg>.md) is shown with both.

A run with samples can be explored (explorer.py): descriptors of the individuals of each saved
sample on the CVT partition and the maze, with a slider over the generations and a window to show several consecutive samples.
The developmental and mutational distributions of a selected individual are computed on request.
The other view of the explorer, the tree, is a 3D scatter of the recorded population over the generations, in
the first principal components of its projected genotypes (runs with a `population` record). A point
refers to the sampled individual with the closest genotype, which can be opened on the map.

Old W&B groups (pickles, data/<group_id>/) have no config.yaml and are not listed.

Read only. Files: server.py (data -> JSON), explorer.py (loads runs, with JAX), static/ (the page, no build step).
"""
import argparse, json, os, re, sys, time, traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import yaml
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from explorer import Explorer   # first: sets the JAX platform
from src.config import load_config
from src.log import RECORDS, saved_gens

STATIC = Path(__file__).resolve().parent / "static"
NOTES = REPO_ROOT / "notes" / "experiments"
# Shown in the tables and as shortcuts above the curves: metric -> label
HEADLINE = {"coverage": "coverage", "qd_score": "qd_score", "avg_fitness": "avg_fitness",
            "d:B:H_128 (avg)": "H(d)", "m:B:H_128 (avg)": "H(m)", "Djs_md_128 (avg)": "Djs(m, d)",
            "avg_genetic_distance": "genetic dist.", "avg_phenotypic_distance": "phenotypic dist."}


# ---------------------------------------------------------------------------
# Reading a run folder
# ---------------------------------------------------------------------------

def find_runs(root: Path) -> list[str]:
    """Run folders under `root`, relative. Does not descend into them (thousands of sample files)."""
    runs = []
    for d, subdirs, files in os.walk(root):
        if "config.yaml" in files:
            runs.append(Path(d).relative_to(root).as_posix())
            subdirs.clear()
        else:
            subdirs[:] = [s for s in subdirs if not s.startswith(".")]
    return sorted(runs, key=natural_key)


def natural_key(name: str) -> list:
    """Sort key with numbers compared as numbers (decimals too: 0.25 < 0.5 < 1.0)."""
    return [(0, float(t), "") if i % 2 else (1, 0.0, t) for i, t in enumerate(re.split(r"(\d+(?:\.\d+)?)", name))]


def _rows(lines):
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:   # line being written, or cut by a killed job
            continue
        if isinstance(row, dict) and "step" in row:
            yield row


_CACHE: dict[tuple, tuple] = {}


def _cached(kind: str, f: Path, compute):
    """compute() cached until the file changes (metrics.jsonl grows while the run trains)."""
    st = f.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _CACHE.get((kind, f))
    if hit is None or hit[0] != stamp:
        hit = _CACHE[kind, f] = (stamp, compute())
    return hit[1]


def metric_columns(run_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """metrics.jsonl as {metric: (steps, values)}, only the rows where the metric was computed."""
    f = run_dir / "metrics.jsonl"

    def read():
        cols: dict[str, tuple[list, list]] = {}
        with f.open() as fh:
            for row in _rows(fh):
                for k, v in row.items():
                    if k != "step" and isinstance(v, (int, float)) and np.isfinite(v):
                        c = cols.setdefault(k, ([], []))
                        c[0].append(row["step"]); c[1].append(v)
        return {k: (np.asarray(s), np.asarray(v, dtype=float)) for k, (s, v) in cols.items()}
    return _cached("columns", f, read) if f.exists() else {}


def last_metrics(run_dir: Path, tail: int = 1 << 16) -> dict[str, float]:
    """Last logged value of every metric, from the end of metrics.jsonl only."""
    f = run_dir / "metrics.jsonl"

    def read():
        with f.open("rb") as fh:
            fh.seek(max(0, f.stat().st_size - tail))
            lines = fh.read().decode(errors="replace").splitlines()
        out = {}
        for row in _rows(lines):
            out.update({k: v for k, v in row.items() if isinstance(v, (int, float)) and np.isfinite(v)})
        return out
    return _cached("last", f, read) if f.exists() else {}


def _config(run_dir: Path) -> dict:
    """Resolved config ({} if unreadable, e.g. half-copied)."""
    f = run_dir / "config.yaml"

    def read():
        try:
            cfg = load_config(f)
        except (OSError, yaml.YAMLError):
            return {}
        return cfg if isinstance(cfg, dict) else {}
    return _cached("config", f, read)


def run_status(run_dir: Path) -> dict:
    """Generations done (last metrics row or checkpoint) and headline metrics at the last row."""
    last, ckpts = last_metrics(run_dir), saved_gens(run_dir / "ckpts")
    gen = max(int(last.get("step", 0)), ckpts[-1] if ckpts else 0)
    total = _config(run_dir).get("train_steps")
    return {"gen": gen, "train_steps": total, "done": total is not None and gen >= total,
            "last": {k: last[k] for k in HEADLINE if k in last}}


def run_details(root: Path, rel: str) -> dict:
    d, cfg = root / rel, _config(root / rel)
    saved = {}
    for name in ("ckpts", "samples", *RECORDS):
        gens = saved_gens(d / name)
        if gens:
            saved[name] = {"files": len(gens), "first": gens[0], "last": gens[-1]}
    try:
        git = yaml.safe_load((d / "git.yaml").read_text()) or []
    except (OSError, yaml.YAMLError):
        git = []
    return {"path": rel, **run_status(d), "seed": cfg.get("seed"), "params": (cfg.get("sweep") or {}).get("params") or {},
            "saved": saved, "git": git, "config": (d / "config.yaml").read_text(),
            "images": [f"{rel}/{f.name}" for f in sorted(d.glob("*.png"))]}


def find_note(rel: str) -> dict | None:
    """Note of the experiment that contains `rel` (mirrored path, deepest first)."""
    parts = Path(rel).parts
    for n in range(len(parts), 0, -1):
        f = NOTES.joinpath(*parts[:n]).with_name(parts[n - 1] + ".md")
        if f.is_file():
            text = f.read_text()
            status = re.search(r"\*\*Status:\*\*\s*(.+)", text)
            return {"path": f.relative_to(REPO_ROOT).as_posix(), "experiment": "/".join(parts[:n]),
                    "status": status.group(1).strip() if status else None, "text": text}
    return None


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

def curves(root: Path, groups: list[tuple[str, list[str]]], key: str, points: int = 400) -> dict:
    """Metric `key` against generations for groups of runs, on a common grid.

    The generations are cut into at most `points` equal intervals; a run's value is its mean over each
    interval (linear interpolation where nothing was logged, nothing outside its logged range).
    Per group: mean, min and max over its runs and `n`, the number of runs that reached that point.
    `grid` holds the last generation of each interval."""
    cols = {r: metric_columns(root / r) for _, runs in groups for r in runs}
    keys = sorted({k for c in cols.values() for k in c})
    data = {r: c[key] for r, c in cols.items() if key in c}
    out = {"key": key, "keys": keys, "grid": [], "series": []}
    if not data:
        return out
    last = max(1, max(int(s[-1]) for s, _ in data.values()))
    P = max(1, min(points, max(len(s) for s, _ in data.values())))
    grid = np.arange(1, P + 1) * last / P

    def on_grid(steps, values):
        i = np.clip(np.ceil(steps * P / last - 1e-9).astype(int) - 1, 0, P - 1)
        n = np.bincount(i, minlength=P)
        at = np.flatnonzero(n)
        means = np.bincount(i, weights=values, minlength=P)[at] / n[at]
        return np.interp(np.arange(P), at, means, left=np.nan, right=np.nan)

    clean = lambda a: [float(v) if np.isfinite(v) else None for v in a]
    for name, runs in groups:
        runs = [r for r in runs if r in data]
        if not runs:
            out["series"].append({"name": name, "n_runs": 0})   # kept: the colour of a series is its index
            continue
        arr = np.stack([on_grid(*data[r]) for r in runs])
        ok = np.isfinite(arr)
        n = ok.sum(0)
        mean = np.where(n > 0, np.where(ok, arr, 0).sum(0) / np.maximum(n, 1), np.nan)
        out["series"].append({"name": name, "n_runs": len(runs), "n": n.tolist(), "mean": clean(mean),
                              "lo": clean(np.where(ok, arr, np.inf).min(0)), "hi": clean(np.where(ok, arr, -np.inf).max(0)),
                              "last": float(np.mean([data[r][1][-1] for r in runs]))})
    out["grid"] = np.round(grid).astype(int).tolist()
    return out


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

class RunIndex:
    """Cached list of the run folders under the data root (refreshed on demand). Only paths of this
    list, or folders above them, are ever read."""

    def __init__(self, root: Path):
        self.root, self.runs, self.time = root, [], 0.0

    def get(self, refresh: bool = False) -> list[str]:
        if refresh or time.time() - self.time > 60:
            self.runs, self.time = find_runs(self.root), time.time()
        # a run folder can be deleted between two scans
        return [r for r in self.runs if (self.root / r / "config.yaml").exists()]

    def children(self, rel: str, refresh: bool = False) -> tuple[bool, list[tuple[str, list[str]]]]:
        """(is `rel` a run, [(child name, runs under it), ...])."""
        runs, prefix = self.get(refresh), rel + "/" if rel else ""
        if rel in runs:
            return True, []
        out: dict[str, list[str]] = {}
        for r in runs:
            if r.startswith(prefix):
                out.setdefault(r[len(prefix):].split("/")[0], []).append(r)
        if rel and not out:
            raise FileNotFoundError(f"no runs under {rel!r}")
        return False, sorted(out.items(), key=lambda kv: natural_key(kv[0]))

    def browse(self, rel: str, refresh: bool = False) -> dict:
        is_run, children = self.children(rel, refresh)
        prefix, entries = rel + "/" if rel else "", []
        for name, runs in children:
            status = [run_status(self.root / r) for r in runs]
            values = {k: [s["last"][k] for s in status if k in s["last"]] for k in HEADLINE}
            path = prefix + name
            note = find_note(path)
            entries.append({
                "name": name, "path": path, "is_run": runs == [path],
                "n_runs": len(runs), "n_done": sum(s["done"] for s in status),
                "gen_min": min(s["gen"] for s in status), "gen_max": max(s["gen"] for s in status),
                "train_steps": max((s["train_steps"] or 0 for s in status), default=0),
                "last": {k: float(np.mean(v)) for k, v in values.items() if v},
                "note_status": note["status"] if note and note["experiment"] == path else None})
        return {"path": rel, "is_run": is_run, "headline": HEADLINE, "entries": entries,
                "run": run_details(self.root, rel) if is_run else None, "note": find_note(rel)}

    def curves(self, rel: str, key: str) -> dict:
        """One series per child (a run, or the runs of a condition), or the run itself. Not for the data
        root (unrelated experiments)."""
        if not rel:
            raise ValueError("pick an experiment folder")
        is_run, children = self.children(rel)
        return curves(self.root, [(rel.rsplit("/", 1)[-1], [rel])] if is_run else children, key)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def make_app(data_root: Path) -> FastAPI:
    app = FastAPI()

    @app.middleware("http")
    async def no_stale_ui(request, call_next):
        """Browsers must revalidate the UI files (they change during development)."""
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.mount("/files", StaticFiles(directory=data_root), name="files")   # run figures
    run_index, explorer = RunIndex(data_root), Explorer(data_root)

    def respond(fn, *args):
        try:
            return JSONResponse(fn(*args))
        except (ValueError, FileNotFoundError) as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        except Exception as e:   # a run that the current code cannot rebuild, a truncated file...
            traceback.print_exc()
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)

    def respond_run(fn, path, *args):
        path = path.strip("/")
        if path not in run_index.get():
            return JSONResponse({"error": f"no run {path!r}"}, status_code=404)
        return respond(fn, path, *args)

    @app.get("/")
    def index():
        return HTMLResponse((STATIC / "index.html").read_text())

    @app.get("/api/browse")
    def browse(path: str = "", refresh: bool = False):
        return respond(run_index.browse, path.strip("/"), refresh)

    @app.get("/api/curves")
    def get_curves(path: str, key: str = "coverage"):
        return respond(run_index.curves, path.strip("/"), key)

    @app.get("/api/explore")
    def explore(path: str):
        return respond_run(explorer.load, path)

    @app.get("/api/samples")
    def samples(path: str, gens: str):
        """gens: comma-separated generations."""
        return respond_run(lambda rel: explorer.samples(rel, [int(g) for g in gens.split(",")]), path)

    @app.get("/api/tree")
    def tree(path: str):
        return respond_run(explorer.tree, path)

    @app.get("/api/closest")
    def closest(path: str, gen: int, niche: int):
        return respond_run(explorer.closest, path, gen, niche)

    @app.get("/api/distribution")
    def distribution(path: str, gen: int, index: int, kind: str, n: int):
        return respond_run(explorer.distribution, path, gen, index, kind, n)

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=REPO_ROOT / "data", help="folder containing the runs")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    import uvicorn
    print(f"[webui] runs from {args.data.resolve()} -> http://{args.host}:{args.port}", flush=True)
    uvicorn.run(make_app(args.data.resolve()), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
