"""
viz/app.py — FastAPI backend for the QD experiment viewer.

Run from the project root:
    uv run python viz/app.py
Then open http://localhost:8000
"""
import io
import sys
import base64
import pickle
import zipfile
from pathlib import Path
from typing import Optional, Any

import numpy as np

# Ensure the project root is importable (needed for pickle to reconstruct src.* types)
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
import uvicorn

DATA_DIR = Path("data")
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="QD Experiment Viewer")


# ── Data helpers ──────────────────────────────────────────────────────────────

def _read_cfg(group_id: str) -> Optional[dict]:
    folder = DATA_DIR / group_id
    zip_path = DATA_DIR / f"{group_id}.zip"
    try:
        if folder.exists():
            cfg_path = folder / "cfg.pkl"
            if cfg_path.exists():
                with open(cfg_path, "rb") as f:
                    return pickle.load(f)
        if zip_path.exists():
            with zipfile.ZipFile(zip_path) as zf:
                with zf.open(f"{group_id}/cfg.pkl") as f:
                    return pickle.load(f)
    except Exception:
        pass
    return None


def _get_seed_info(group_id: str) -> dict:
    folder = DATA_DIR / group_id
    zip_path = DATA_DIR / f"{group_id}.zip"

    if folder.exists():
        seeds = sorted(
            int(d.name) for d in folder.iterdir()
            if d.is_dir() and d.name.isdigit()
        )
        seeds_with_metrics = [s for s in seeds if (folder / str(s) / "metrics.pkl").exists()]
        return {"seeds": seeds, "seeds_with_metrics": seeds_with_metrics, "zipped": False}

    if zip_path.exists():
        try:
            with zipfile.ZipFile(zip_path) as zf:
                names = set(zf.namelist())
                seed_dirs = sorted({
                    int(Path(n).parts[1])
                    for n in names
                    if len(Path(n).parts) >= 2 and Path(n).parts[1].isdigit()
                })
                seeds_with_metrics = [
                    s for s in seed_dirs
                    if f"{group_id}/{s}/metrics.pkl" in names
                ]
            return {"seeds": seed_dirs, "seeds_with_metrics": seeds_with_metrics, "zipped": True}
        except Exception:
            pass

    return {"seeds": [], "seeds_with_metrics": [], "zipped": False}


def _cfg_summary(cfg: Optional[dict]) -> dict:
    if not cfg:
        return {}
    return {
        "task":       cfg.get("task",       {}).get("which"),
        "policy":     cfg.get("policy",     {}).get("which"),
        "repertoire": cfg.get("repertoire", {}).get("which"),
        "mutation":   cfg.get("mutation",   {}).get("which"),
        "train_steps": cfg.get("train_steps"),
        "N":           cfg.get("N"),
        "K":           cfg.get("K"),
        "nb_centroids": cfg.get("nb_centroids"),
    }


# ── API routes ────────────────────────────────────────────────────────────────

@app.get("/api/groups")
def list_groups():
    if not DATA_DIR.exists():
        return []
    groups = []
    seen: set[str] = set()
    for p in sorted(DATA_DIR.iterdir()):
        gid = p.stem
        if gid in seen or not (p.is_dir() or p.suffix == ".zip"):
            continue
        seen.add(gid)
        cfg = _read_cfg(gid)
        seed_info = _get_seed_info(gid)
        groups.append({
            "id":        gid,
            "zipped":    seed_info["zipped"],
            "n_seeds":   len(seed_info["seeds"]),
            "n_metrics": len(seed_info["seeds_with_metrics"]),
            "cfg":       _cfg_summary(cfg),
        })
    return groups


@app.get("/api/groups/{group_id}")
def get_group(group_id: str):
    cfg = _read_cfg(group_id)
    seed_info = _get_seed_info(group_id)
    if not seed_info["seeds"] and cfg is None:
        raise HTTPException(status_code=404, detail="Group not found")
    seeds_with_lineages = []
    for s in seed_info["seeds_with_metrics"]:
        try:
            m = _read_metrics(group_id, s)
            if m and "lineages" in m:
                seeds_with_lineages.append(s)
        except Exception:
            pass
    return {
        "id":                   group_id,
        "zipped":               seed_info["zipped"],
        "seeds":                seed_info["seeds"],
        "seeds_with_metrics":   seed_info["seeds_with_metrics"],
        "seeds_with_lineages":  seeds_with_lineages,
        "cfg":                  cfg,
    }


_map_image_cache: dict = {}  # { "group_id:seed": base64_png }


def _read_ckpt(group_id: str, seed: int) -> Optional[Any]:
    folder   = DATA_DIR / group_id
    zip_path = DATA_DIR / f"{group_id}.zip"
    if folder.exists():
        ckpt = folder / str(seed) / "ckpts" / "data.pkl"
        if ckpt.exists():
            with open(ckpt, "rb") as f:
                return pickle.load(f)
    if zip_path.exists():
        inner = f"{group_id}/{seed}/ckpts/data.pkl"
        with zipfile.ZipFile(zip_path) as zf:
            if inner in zf.namelist():
                with zf.open(inner) as f:
                    return pickle.load(io.BytesIO(f.read()))
    return None


def _read_metrics(group_id: str, seed: int) -> Optional[dict]:
    folder = DATA_DIR / group_id
    zip_path = DATA_DIR / f"{group_id}.zip"
    if folder.exists():
        p = folder / str(seed) / "metrics.pkl"
        if p.exists():
            with open(p, "rb") as f:
                return pickle.load(f)
    if zip_path.exists():
        inner = f"{group_id}/{seed}/metrics.pkl"
        with zipfile.ZipFile(zip_path) as zf:
            if inner in zf.namelist():
                with zf.open(inner) as f:
                    return pickle.load(io.BytesIO(f.read()))
    return None


@app.get("/api/groups/{group_id}/{seed}/map-image")
def get_map_image(group_id: str, seed: int):
    cache_key = f"{group_id}:{seed}"
    if cache_key in _map_image_cache:
        return _map_image_cache[cache_key]

    state = _read_ckpt(group_id, seed)
    if state is None:
        raise HTTPException(status_code=404, detail="Checkpoint not found")

    cfg = _read_cfg(group_id)
    task_cfg = cfg.get("task", {}) if cfg else {}

    from src.plot import plot_repertoire
    fig, ax = plt.subplots(figsize=(5, 5))
    try:
        plot_repertoire(state.repertoire, ax=ax)
    except Exception as e:
        plt.close(fig)
        raise HTTPException(status_code=500, detail=f"Render error: {e}")

    if task_cfg.get("which") == "kpx":
        map_name = task_cfg.get("map", "standard")
        try:
            from kheperax.envs.maze_maps import KHEPERAX_MAZES
            if map_name in KHEPERAX_MAZES:
                for seg in KHEPERAX_MAZES[map_name].segments:
                    ax.plot(
                        [seg.p1.x, seg.p2.x], [seg.p1.y, seg.p2.y],
                        color="k", linewidth=5,
                    )
        except Exception:
            pass

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=96, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode()

    result = {"image": img_b64, "task": task_cfg.get("which")}
    _map_image_cache[cache_key] = result
    return result


WANDB_PROJECT = "erpl/ednn"
_wandb_cache: dict = {}  # { "group_id:metric1,metric2": {runs: [...]} }


@app.get("/api/groups/{group_id}/wandb")
def get_wandb_history(group_id: str, metrics: str = "coverage"):
    metric_list = [m.strip() for m in metrics.split(",") if m.strip()]
    if not metric_list:
        raise HTTPException(status_code=400, detail="No metrics specified")

    cache_key = f"{group_id}:{','.join(sorted(metric_list))}"
    if cache_key in _wandb_cache:
        return _wandb_cache[cache_key]

    try:
        import wandb
        api = wandb.Api()
        wb_runs = list(api.runs(WANDB_PROJECT, filters={"group": group_id}))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"W&B API error: {e}")

    if not wb_runs:
        return {"runs": [], "metrics": metric_list, "group": group_id}

    result_runs = []
    for run in wb_runs:
        try:
            h = run.history(keys=metric_list, samples=500, pandas=True)
            if h.empty:
                continue
            entry: dict = {"id": run.id, "name": run.name, "steps": h["_step"].tolist()}
            for m in metric_list:
                entry[m] = h[m].ffill().tolist() if m in h.columns else []
            result_runs.append(entry)
        except Exception:
            continue

    data = {"runs": result_runs, "metrics": metric_list, "group": group_id}
    _wandb_cache[cache_key] = data
    return data


_lineages_cache: dict = {}


@app.get("/api/groups/{group_id}/{seed}/lineages")
def get_lineages(group_id: str, seed: int):
    cache_key = f"{group_id}:{seed}"
    if cache_key in _lineages_cache:
        return _lineages_cache[cache_key]

    metrics = _read_metrics(group_id, seed)
    if metrics is None or "lineages" not in metrics:
        raise HTTPException(status_code=404, detail="No lineage data for this seed")

    lin_data = metrics["lineages"]
    delta    = lin_data["delta"]
    sc_list  = lin_data["step_centroids"]
    ss_list  = lin_data["step_sizes"]

    # Build flat scatter arrays and dicts for lineage reconstruction
    xs, ys, zs, mk_sizes = [], [], [], []
    sc_dict: dict = {}
    ss_dict: dict = {}

    for i, (cents, szs) in enumerate(zip(sc_list, ss_list)):
        c = np.array(cents)
        s = np.array(szs)
        if c.shape[0] == 0:
            continue
        t = i   # raw sample-step index = actual training step
        xs.extend(c[:, 0].tolist())
        ys.extend(c[:, 1].tolist())
        zs.extend([t] * c.shape[0])
        mk_sizes.extend(s.tolist())
        sc_dict[t] = c
        ss_dict[t] = s

    from src.analysis.tree_analysis import reconstruct_lineages
    lineages = reconstruct_lineages(sc_dict, ss_dict)

    # Encode all lineage paths in a single trace (None = line break between lineages)
    lx: list = []
    ly: list = []
    lz: list = []
    for lin_obj in lineages:
        cents = np.array(lin_obj.centroids)   # tip→root
        steps = lin_obj.step_values           # tip→root
        lx.extend(cents[:, 0].tolist()); lx.append(None)
        ly.extend(cents[:, 1].tolist()); ly.append(None)
        lz.extend([float(s) for s in steps]); lz.append(None)

    result = {
        "delta":       int(delta),
        "n_lineages":  len(lineages),
        "scatter":     {"x": xs, "y": ys, "z": zs, "size": [float(v) for v in mk_sizes]},
        "lines":       {"x": lx, "y": ly, "z": lz},
    }
    _lineages_cache[cache_key] = result
    return result


_centroid_samples_cache: dict = {}


@app.get("/api/groups/{group_id}/{seed}/centroid-samples")
def get_centroid_samples(group_id: str, seed: int, step: int, cx: float, cy: float):
    """
    Return m_samples (2D BDs) for the cluster nearest to (cx, cy) at the given
    raw centroid step index.

    step : raw index into step_centroids / step_labels
    cx, cy : first two PCA dimensions of the clicked centroid
    """
    cache_key = f"{group_id}:{seed}:{step}:{cx:.4f}:{cy:.4f}"
    if cache_key in _centroid_samples_cache:
        return _centroid_samples_cache[cache_key]

    metrics = _read_metrics(group_id, seed)
    if metrics is None or "lineages" not in metrics:
        raise HTTPException(status_code=404, detail="No lineage data for this seed")

    lin_data    = metrics["lineages"]
    delta       = int(lin_data["delta"])
    sc_list     = lin_data["step_centroids"]   # list of (n_clusters, 16) arrays
    labels_list = lin_data["step_labels"]      # list of (delta*sample_size,) arrays

    if step < 0 or step >= len(sc_list):
        raise HTTPException(status_code=400, detail=f"step index {step} out of range")

    cents  = np.array(sc_list[step])          # (n_clusters, 16)
    labels = np.array(labels_list[step])      # (delta*sample_size,)

    if cents.shape[0] == 0:
        raise HTTPException(status_code=404, detail="No clusters at this step")

    # Find nearest centroid by first-2-dim distance
    dists = np.linalg.norm(cents[:, :2] - np.array([[cx, cy]]), axis=-1)
    lineage_label = int(np.argmin(dists))

    # Build step_m_samples[step] from metrics["samples"] window [step, step+delta)
    if "samples" not in metrics:
        raise HTTPException(status_code=404, detail="No sample data for this seed")

    sample_keys  = sorted(metrics["samples"].keys())
    window_keys  = sample_keys[step: step + delta]
    if not window_keys:
        raise HTTPException(status_code=404, detail="No samples in window")

    try:
        m_stack = np.stack([
            np.array(metrics["samples"][k]["m_samples"]) for k in window_keys
        ])  # (len(window), sample_size, 128, 2)
        d_stack = np.stack([
            np.array(metrics["samples"][k]["d_samples"]) for k in window_keys
        ])
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to build sample stack: {exc}")

    n_evals = m_stack.shape[2]          # evaluations per genotype (K=128)
    m_flat  = m_stack.reshape(-1, n_evals, 2)  # (delta*sample_size, n_evals, 2)
    d_flat  = d_stack.reshape(-1, n_evals, 2)

    # Align lengths (may differ near the end of the sequence)
    n    = min(len(labels), m_flat.shape[0])
    mask = labels[:n] == lineage_label
    ms   = m_flat[:n][mask]   # (n_genotypes, n_evals, 2)
    ds   = d_flat[:n][mask]

    # Return per-genotype arrays so the frontend can show individual traces
    result = {
        "m_points":    ms.reshape(-1, 2).tolist(),   # flat: n_genotypes*n_evals points
        "d_points":    ds.reshape(-1, 2).tolist(),
        "n_genotypes": int(mask.sum()),
        "n_evals":     n_evals,
        "step":        step,
        "cluster":     lineage_label,
        "n_clusters":  int(cents.shape[0]),
    }
    _centroid_samples_cache[cache_key] = result
    return result


_map_segments_cache: dict = {}


@app.get("/api/groups/{group_id}/map-segments")
def get_map_segments(group_id: str):
    if group_id in _map_segments_cache:
        return _map_segments_cache[group_id]
    cfg = _read_cfg(group_id)
    task_cfg = cfg.get("task", {}) if cfg else {}
    if task_cfg.get("which") != "kpx":
        return {"x": [], "y": []}
    map_name = task_cfg.get("map", "standard")
    try:
        from kheperax.envs.maze_maps import KHEPERAX_MAZES
        if map_name not in KHEPERAX_MAZES:
            return {"x": [], "y": []}
        xs: list = []
        ys: list = []
        for seg in KHEPERAX_MAZES[map_name].segments:
            xs += [seg.p1.x, seg.p2.x, None]
            ys += [seg.p1.y, seg.p2.y, None]
        result = {"x": xs, "y": ys}
    except Exception:
        result = {"x": [], "y": []}
    _map_segments_cache[group_id] = result
    return result


_finals_cache: dict = {}


@app.get("/api/groups/{group_id}/finals")
def get_group_finals(group_id: str):
    if group_id in _finals_cache:
        return _finals_cache[group_id]
    try:
        import wandb
        api = wandb.Api()
        wb_runs = list(api.runs(WANDB_PROJECT, filters={"group": group_id}))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"W&B API error: {e}")
    wb_runs.sort(key=lambda r: r.created_at)  # seed 0 = oldest run
    FINAL_METRICS = ["coverage", "D:B:H_128 (avg)", "DM:B:H_128 (avg)", "qd_score"]
    result = []
    for run in wb_runs:
        finals = {m: None for m in FINAL_METRICS}
        try:
            h = run.history(keys=FINAL_METRICS, samples=500, pandas=True)
            for m in FINAL_METRICS:
                if m in h.columns:
                    col = h[m].dropna()
                    if not col.empty:
                        finals[m] = float(col.iloc[-1])
        except Exception:
            pass
        result.append({"id": run.id, "finals": finals})
    _finals_cache[group_id] = result
    return result


# ── Serve frontend ────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def root(response: Response):
    response.headers["Cache-Control"] = "no-store"
    return (STATIC_DIR / "index.html").read_text()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
