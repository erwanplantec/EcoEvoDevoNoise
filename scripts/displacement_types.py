"""Displacement types, read only (uv run python -m scripts.displacement_types; needs data/baseline_short/events_list.csv).
Displacement types (read only). A kept node n, followed within its branch (single kept child) for i = 1..window:
held = share of n's territory still held, sum_x w_n,x [w_f,x >= support] / sum w_n; inside = share of f's territory on n's,
sum_x w_f,x [w_n,x >= support] / sum w_f. Displaced at the first step where held < 0.5 or inside < 0.5:
contraction (held < .5, inside >= .5), expansion (held >= .5, inside < .5), translation (both < .5).
Consecutive displaced nodes of a branch count once (the first). Coincidence with replacements of events_list.csv whose
replaced node / main taker is on the branch from n to f, found within [t_n - window, t_f]."""
import numpy as np, pandas as pd
from pathlib import Path
from scripts.count_events import Tree, PARAMS
from src.analysis.species_tree import load_tree
P=PARAMS; E=pd.read_csv("data/baseline_short/events_list.csv")
held=lambda t,a,b: float((t.w[a]*(t.w[b]>=P["support"])).sum()/max(t.w[a].sum(),1e-9))
inside=lambda t,a,b: float((t.w[b]*(t.w[a]>=P["support"])).sum()/max(t.w[b].sum(),1e-9))
D=[]
for seed,g in E.groupby("seed"):
    t=Tree(load_tree(Path(f"data/baseline_short/{seed}")),P)
    found={}
    for n in np.flatnonzero(t.kept):
        f,branch=n,[n]
        for i in range(P["window"]):
            if len(t.children[f])!=1: break
            f=t.children[f][0]; branch.append(f)
            h,s=held(t,n,f),inside(t,n,f)
            if h<.5 or s<.5:
                kind="translation" if (h<.5 and s<.5) else ("contraction" if h<.5 else "expansion")
                found[n]=dict(seed=seed,n=int(n),t0=int(t.time[n]),t1=int(t.time[f]),branch=branch,kind=kind); break
    rep=g[g.kind.str.contains("replacement")]
    for n,e in found.items():
        if t.parent[n] in found: continue
        w=rep[(rep.time>=e["t0"]-t.step*P["window"])&(rep.time<=e["t1"])]; nodes=set(e["branch"])
        e["replaced"]=bool(w.node.astype(int).isin(nodes).any()); e["taker"]=bool(w.other.astype(int).isin(nodes).any())
        D.append(e)
D=pd.DataFrame(D); seeds=sorted(E.seed.unique())
def line(x,lab):
    per=x.groupby("seed").size().reindex(seeds,fill_value=0)
    nb=~x.replaced&~x.taker
    print(f"{lab:13s} {per.mean():5.1f} [{per.min():2d}, {per.max():2d}] | replaced {100*x.replaced.mean():3.0f}%  taker {100*x.taker.mean():3.0f}%"
          f"  (both {100*(x.replaced&x.taker).mean():2.0f}%)  neither {100*nb.mean():3.0f}%")
print("type          per run [min,max] | coincides with a replacement, as ...")
for k in ["contraction","expansion","translation"]: line(D[D.kind==k],k)
line(D,"all")
for a,b in [(0,1500),(1500,5001)]:
    print(f"\nstart {a}-{b}:")
    for k in ["contraction","expansion","translation"]: line(D[(D.kind==k)&(D.t0>=a)&(D.t0<b)],k)
